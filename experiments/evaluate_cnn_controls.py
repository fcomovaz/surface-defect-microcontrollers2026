"""CLI entry point for GPU/PyTorch CNN rigor controls and multi-seed evaluations.

Executes sequentially on the designated PyTorch device (GTX 1050 CUDA):
1. `audit`: Re-evaluates all 224 existing seed-42 checkpoints in `results/cnn/` under
   `fixed_05`, `val_f1_unguarded`, and `val_f1_guarded`, plus zero-shot `std -> inv`.
2. `pretrained`: Fine-tunes ImageNet-pretrained MobileNetV3-Small (`mobilenetv3_pretrained`).
3. `multiseed`: Trains scratch CNNs for additional seeds (43, 44) and combines with seed 42.
4. `pol_aug`: Trains `small_cnn` and `tiny_resnet` (seed 42) with hflip + 50% polarity flip.
5. `aggregate`: Generates clean CSV/JSON summaries strictly under `results/rigor/cnn/`.

Usage (PowerShell from `code/`):
    .\\.venv\\Scripts\\python.exe -m experiments.evaluate_cnn_controls --config configs/rigor/cnn_controls.toml --dry-run
    .\\.venv\\Scripts\\python.exe -m experiments.evaluate_cnn_controls --config configs/rigor/cnn_controls.toml --task all
"""

from __future__ import annotations

import argparse
import csv
from dataclasses import replace
import json
import logging
from pathlib import Path
import platform
import statistics
import sys
import time
from typing import Any, Mapping, Sequence

import numpy as np
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from configs.logging import configure_logging, logger
from src.models.cnn.architectures import create_model
from src.models.cnn.architectures.common import seed_everything, select_device
from src.models.cnn.data import CnnDatasetPartition, load_cnn_partition
from src.models.rigor_cnn import (
    FullEvaluationRecord,
    PolarityAugmentedDataset,
    RigorCnnConfig,
    build_base_cnn_config,
    build_pretrained_mobilenet,
    evaluate_model_rigor,
    evaluation_record_to_flat_dict,
    load_rigor_cnn_config,
    model_param_counts,
    train_rigor_model,
)

METRIC_KEYS_FOR_AGG: tuple[str, ...] = (
    "roc_auc",
    "pr_auc",
    "acc_fixed_05",
    "bal_acc_fixed_05",
    "prec_fixed_05",
    "rec_fixed_05",
    "f1_fixed_05",
    "acc_unguarded",
    "bal_acc_unguarded",
    "prec_unguarded",
    "rec_unguarded",
    "f1_unguarded",
    "acc_guarded",
    "bal_acc_guarded",
    "prec_guarded",
    "rec_guarded",
    "f1_guarded",
)

COLLAPSE_COUNT_KEYS: tuple[str, ...] = (
    "test_collapsed_fixed_05",
    "val_collapsed_unguarded",
    "test_collapsed_unguarded",
    "val_collapsed_guarded",
    "val_all_collapsed_fallback_05",
    "test_collapsed_guarded",
)


def build_parser() -> argparse.ArgumentParser:
    """Build CLI argument parser for CNN rigor control experiments."""
    parser = argparse.ArgumentParser(
        prog="python -m experiments.evaluate_cnn_controls",
        description="Run PyTorch/GPU CNN rigor evaluations, pretrained baselines, multi-seed sweeps, and polarity controls.",
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("configs/rigor/cnn_controls.toml"),
        help="Path to TOML configuration (default: configs/rigor/cnn_controls.toml).",
    )
    parser.add_argument(
        "--task",
        choices=["all", "audit", "pretrained", "multiseed", "pol_aug", "aggregate"],
        default="all",
        help="Sub-experiment to execute sequentially (default: all).",
    )
    parser.add_argument(
        "--device",
        choices=["auto", "cpu", "cuda"],
        default=None,
        help="Execution device override (default: from TOML).",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        default=False,
        help="Re-run and overwrite existing per-run incremental JSON caches.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        default=False,
        help="Validate configs, checkpoint discovery, partition loading, and forward passes without training.",
    )
    return parser


def _mean_sd(values: Sequence[float]) -> tuple[float, float]:
    """Compute sample mean and sample SD (ddof=1 when n>=2 else 0.0)."""
    if not values:
        return 0.0, 0.0
    m = float(statistics.mean(values))
    s = float(statistics.stdev(values)) if len(values) >= 2 else 0.0
    return m, s


def _write_csv(path: Path, rows: Sequence[Mapping[str, object]]) -> None:
    """Write a sequence of uniform dictionaries to CSV."""
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    fieldnames = list(rows[0].keys())
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def _write_json(path: Path, payload: Mapping[str, object]) -> None:
    """Write JSON payload with clean formatting."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)


def _read_json(path: Path) -> Any:
    """Read JSON payload from disk."""
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def _all_dataset_targets(rigor_cfg: RigorCnnConfig) -> list[tuple[str, str | None]]:
    """Return ordered list of `(dataset_key, object_name)` across KolektorSDD2 and 15 MVTec categories."""
    targets: list[tuple[str, str | None]] = [("kolektorsdd2", None)]
    mvtec_cfg = build_base_cnn_config(rigor_cfg, "mvtecad", inverted=False, pretrained=False)
    for obj in mvtec_cfg.subdatasets:
        targets.append(("mvtecad", obj))
    return targets


def _dataset_tag(dataset_key: str, inverted: bool) -> str:
    """Return canonical dataset directory tag (`kolektorsdd2[-inverted]` or `mvtec-ad[-inverted]`)."""
    base = "kolektorsdd2" if dataset_key == "kolektorsdd2" else "mvtec-ad"
    return f"{base}-inverted" if inverted else base


def _existing_ckpt_dir(
    rigor_cfg: RigorCnnConfig,
    dataset_key: str,
    object_name: str | None,
    model_name: str,
    inverted: bool,
) -> Path:
    """Resolve read-only checkpoint directory under `results/cnn/`."""
    ds_tag = _dataset_tag(dataset_key, inverted)
    obj_tag = object_name if object_name is not None else "full"
    return rigor_cfg.existing_cnn_results_dir / ds_tag / obj_tag / model_name


def _run_cache_path(
    rigor_cfg: RigorCnnConfig,
    experiment_group: str,
    dataset_key: str,
    object_name: str | None,
    model_name: str,
    inverted: bool,
    seed: int,
) -> Path:
    """Resolve incremental JSON cache path under `results/rigor/cnn/runs/`."""
    ds_tag = _dataset_tag(dataset_key, inverted)
    obj_tag = object_name if object_name is not None else "full"
    return (
        rigor_cfg.results_dir
        / "runs"
        / experiment_group
        / ds_tag
        / obj_tag
        / model_name
        / f"seed_{seed}.json"
    )


def _load_state_dict_into_model(
    model_name: str,
    ckpt_path: Path,
    device: torch.device,
) -> torch.nn.Module:
    """Instantiate a scratch model and load checkpoint weights."""
    model = create_model(model_name, num_classes=2)
    try:
        state_dict = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    except TypeError:
        state_dict = torch.load(ckpt_path, map_location="cpu")
    model.load_state_dict(state_dict)
    return model.to(device).eval()


def run_dry_run(rigor_cfg: RigorCnnConfig, device: torch.device) -> None:
    """Validate existing checkpoints, data partitions, PretrainedMobileNetV3, and PolarityAugmentedDataset."""
    targets = _all_dataset_targets(rigor_cfg)
    missing_ckpts: list[Path] = []
    for ds_key, obj in targets:
        for inv in (False, True):
            for model_name in rigor_cfg.scratch_models:
                ckpt = _existing_ckpt_dir(rigor_cfg, ds_key, obj, model_name, inv) / "checkpoint.pt"
                if not ckpt.is_file():
                    missing_ckpts.append(ckpt)
    if missing_ckpts:
        raise FileNotFoundError(
            f"Missing {len(missing_ckpts)} expected seed-42 checkpoints; first: {missing_ckpts[0]}"
        )

    kol_cfg = build_base_cnn_config(rigor_cfg, "kolektorsdd2", inverted=False, pretrained=False)
    mv_cfg = build_base_cnn_config(rigor_cfg, "mvtecad", inverted=False, pretrained=False)
    kol_part = load_cnn_partition(kol_cfg, object_name=None, seed=42)
    mv_part = load_cnn_partition(mv_cfg, object_name=mv_cfg.subdatasets[0], seed=42)

    pre_model = build_pretrained_mobilenet(
        rigor_cfg,
        data_mean=kol_cfg.data.normalize_mean,
        data_std=kol_cfg.data.normalize_std,
        pretrained=True,
    ).to(device).eval()
    with torch.inference_mode():
        sample_out = pre_model(kol_part.X_test[:2].to(device))
    if tuple(sample_out.shape) != (2, 2) or not torch.isfinite(sample_out).all():
        raise RuntimeError(f"PretrainedMobileNetV3 dry-run output invalid: {sample_out.shape}")

    aug_ds = PolarityAugmentedDataset(
        mv_part.X_train[:4],
        mv_part.y_train[:4],
        hflip=rigor_cfg.pol_aug.hflip,
        vflip=rigor_cfg.pol_aug.vflip,
        polarity_flip_prob=rigor_cfg.pol_aug.polarity_flip_prob,
    )
    aug_x, _ = aug_ds[0]
    if tuple(aug_x.shape) != (1, mv_cfg.data.image_size, mv_cfg.data.image_size):
        raise RuntimeError(f"PolarityAugmentedDataset shape invalid: {aug_x.shape}")

    logger.info(
        "Dry-run OK: verified %d existing checkpoints, KSDD2 split=%s, MVTec(%s) split=%s, PretrainedMobileNetV3 params=%s",
        len(targets) * 2 * len(rigor_cfg.scratch_models),
        kol_part.test_counts,
        mv_cfg.subdatasets[0],
        mv_part.test_counts,
        model_param_counts(pre_model),
    )


def run_task1_audit(
    rigor_cfg: RigorCnnConfig,
    device: torch.device,
    overwrite: bool,
) -> dict[str, object]:
    """Task 1: Re-evaluate all 224 existing seed-42 checkpoints and run zero-shot std->inv."""
    cache_path = rigor_cfg.results_dir / "runs" / "audit" / "seed42_audit_and_zeroshot.json"
    if cache_path.is_file() and not overwrite:
        logger.info("Loading cached Task 1 audit results from %s", cache_path)
        return dict(_read_json(cache_path))

    logger.info("Starting Task 1: Auditing 224 seed-42 checkpoints + 112 zero-shot std->inv evaluations...")
    t0 = time.perf_counter()
    rows: list[dict[str, object]] = []
    max_roc_diff = 0.0
    max_pr_diff = 0.0
    max_f1_05_diff = 0.0
    max_f1_ung_diff = 0.0

    for ds_key, obj in _all_dataset_targets(rigor_cfg):
        cfg_std = build_base_cnn_config(rigor_cfg, ds_key, inverted=False, pretrained=False)
        cfg_inv = build_base_cnn_config(rigor_cfg, ds_key, inverted=True, pretrained=False)
        part_std = load_cnn_partition(cfg_std, object_name=obj, seed=42)
        part_inv = load_cnn_partition(cfg_inv, object_name=obj, seed=42)
        cat_type = rigor_cfg.category_type(obj)

        for model_name in rigor_cfg.scratch_models:
            # 1a. Standard-trained -> Standard-test (native) & Inverted-test (zero-shot)
            std_dir = _existing_ckpt_dir(rigor_cfg, ds_key, obj, model_name, inverted=False)
            std_meta = _read_json(std_dir / "metrics_summary.json")
            std_model = _load_state_dict_into_model(model_name, std_dir / "checkpoint.pt", device)
            params, trainable = model_param_counts(std_model)

            rec_std, _, _ = evaluate_model_rigor(
                model=std_model,
                partition=part_std,
                device=device,
                batch_size=cfg_std.training.batch_size,
                policy=rigor_cfg.thresholds,
            )
            max_roc_diff = max(max_roc_diff, abs(rec_std.roc_auc - float(std_meta["metrics"]["roc_auc"])))
            max_pr_diff = max(max_pr_diff, abs(rec_std.pr_auc - float(std_meta["metrics"]["pr_auc"])))
            max_f1_05_diff = max(
                max_f1_05_diff,
                abs(rec_std.fixed_05.f1 - float(std_meta["threshold_calibration"]["test_at_fixed_05"]["f1"])),
            )
            max_f1_ung_diff = max(
                max_f1_ung_diff,
                abs(rec_std.val_f1_unguarded.f1 - float(std_meta["metrics"]["f1"])),
            )

            rows.append(
                evaluation_record_to_flat_dict(
                    dataset_name=cfg_std.dataset_name,
                    object_name=obj,
                    category_type=cat_type,
                    model_name=model_name,
                    seed=42,
                    train_polarity="standard",
                    eval_polarity="standard",
                    eval_regime="native",
                    record=rec_std,
                    params=params,
                    trainable_params=trainable,
                    train_elapsed_s=float(std_meta["timing"]["train_elapsed_s"]),
                    best_epoch=int(std_meta["timing"]["best_epoch"]),
                    best_val_pr_auc=float(std_meta["timing"]["best_val_pr_auc"]),
                    precision_digits=rigor_cfg.float_precision,
                )
            )

            # 1b. Zero-shot std -> inv using standard-calibrated thresholds (zero val leakage)
            rec_zs, _, _ = evaluate_model_rigor(
                model=std_model,
                partition=part_inv,
                device=device,
                batch_size=cfg_inv.training.batch_size,
                policy=rigor_cfg.thresholds,
                precomputed_unguarded_cal=rec_std.unguarded_cal,
                precomputed_guarded_cal=rec_std.guarded_cal,
            )
            rows.append(
                evaluation_record_to_flat_dict(
                    dataset_name=cfg_std.dataset_name,
                    object_name=obj,
                    category_type=cat_type,
                    model_name=model_name,
                    seed=42,
                    train_polarity="standard",
                    eval_polarity="inverted",
                    eval_regime="zeroshot_std_to_inv",
                    record=rec_zs,
                    params=params,
                    trainable_params=trainable,
                    train_elapsed_s=float(std_meta["timing"]["train_elapsed_s"]),
                    best_epoch=int(std_meta["timing"]["best_epoch"]),
                    best_val_pr_auc=float(std_meta["timing"]["best_val_pr_auc"]),
                    precision_digits=rigor_cfg.float_precision,
                )
            )

            # 1c. Inverted-trained -> Inverted-test (native)
            inv_dir = _existing_ckpt_dir(rigor_cfg, ds_key, obj, model_name, inverted=True)
            inv_meta = _read_json(inv_dir / "metrics_summary.json")
            inv_model = _load_state_dict_into_model(model_name, inv_dir / "checkpoint.pt", device)

            rec_inv, _, _ = evaluate_model_rigor(
                model=inv_model,
                partition=part_inv,
                device=device,
                batch_size=cfg_inv.training.batch_size,
                policy=rigor_cfg.thresholds,
            )
            max_roc_diff = max(max_roc_diff, abs(rec_inv.roc_auc - float(inv_meta["metrics"]["roc_auc"])))
            max_pr_diff = max(max_pr_diff, abs(rec_inv.pr_auc - float(inv_meta["metrics"]["pr_auc"])))
            max_f1_05_diff = max(
                max_f1_05_diff,
                abs(rec_inv.fixed_05.f1 - float(inv_meta["threshold_calibration"]["test_at_fixed_05"]["f1"])),
            )
            max_f1_ung_diff = max(
                max_f1_ung_diff,
                abs(rec_inv.val_f1_unguarded.f1 - float(inv_meta["metrics"]["f1"])),
            )

            rows.append(
                evaluation_record_to_flat_dict(
                    dataset_name=cfg_inv.dataset_name,
                    object_name=obj,
                    category_type=cat_type,
                    model_name=model_name,
                    seed=42,
                    train_polarity="inverted",
                    eval_polarity="inverted",
                    eval_regime="native",
                    record=rec_inv,
                    params=params,
                    trainable_params=trainable,
                    train_elapsed_s=float(inv_meta["timing"]["train_elapsed_s"]),
                    best_epoch=int(inv_meta["timing"]["best_epoch"]),
                    best_val_pr_auc=float(inv_meta["timing"]["best_val_pr_auc"]),
                    precision_digits=rigor_cfg.float_precision,
                )
            )

    elapsed = time.perf_counter() - t0
    payload: dict[str, object] = {
        "task": "audit_seed42_and_zeroshot",
        "elapsed_s": round(elapsed, 3),
        "n_rows": len(rows),
        "parity_max_diff": {
            "roc_auc": round(max_roc_diff, 8),
            "pr_auc": round(max_pr_diff, 8),
            "f1_fixed_05": round(max_f1_05_diff, 8),
            "f1_unguarded": round(max_f1_ung_diff, 8),
        },
        "rows": rows,
    }
    _write_json(cache_path, payload)
    logger.info(
        "Completed Task 1 (%d rows) in %.2fs | parity max diff: ROC=%.2e, PR=%.2e, F1@0.5=%.2e, F1_ung=%.2e",
        len(rows),
        elapsed,
        max_roc_diff,
        max_pr_diff,
        max_f1_05_diff,
        max_f1_ung_diff,
    )
    return payload


def _execute_single_training_run(
    *,
    rigor_cfg: RigorCnnConfig,
    experiment_group: str,
    dataset_key: str,
    object_name: str | None,
    model_name: str,
    inverted: bool,
    seed: int,
    partition: CnnDatasetPartition,
    device: torch.device,
    pretrained: bool,
    overwrite: bool,
    polarity_flip_prob: float = 0.0,
    partition_inv: CnnDatasetPartition | None = None,
) -> dict[str, object]:
    """Train one model/seed with incremental caching, returning flat row(s)."""
    cache_file = _run_cache_path(
        rigor_cfg, experiment_group, dataset_key, object_name, model_name, inverted, seed
    )
    if cache_file.is_file() and not overwrite:
        return dict(_read_json(cache_file))

    cnn_cfg = build_base_cnn_config(rigor_cfg, dataset_key, inverted=inverted, pretrained=pretrained)
    if experiment_group == "pol_aug":
        cnn_cfg = replace(
            cnn_cfg,
            augmentation=replace(
                cnn_cfg.augmentation,
                hflip=rigor_cfg.pol_aug.hflip,
                vflip=rigor_cfg.pol_aug.vflip,
            ),
        )

    seed_everything(seed)
    if pretrained:
        model: torch.nn.Module = build_pretrained_mobilenet(
            rigor_cfg,
            data_mean=cnn_cfg.data.normalize_mean,
            data_std=cnn_cfg.data.normalize_std,
            pretrained=True,
        )
    else:
        model = create_model(model_name, num_classes=2)

    params, trainable = model_param_counts(model)
    inverted_train_images: torch.Tensor | None = None
    if experiment_group == "pol_aug" and partition_inv is not None:
        if not torch.equal(partition.y_train, partition_inv.y_train):
            raise ValueError(
                f"Standard and inverted train label order mismatch for {dataset_key}/{object_name}"
            )
        inverted_train_images = partition_inv.X_train

    train_res = train_rigor_model(
        model=model,
        partition=partition,
        cfg=cnn_cfg,
        seed=seed,
        device=device,
        polarity_flip_prob=polarity_flip_prob,
        inverted_train_images=inverted_train_images,
    )

    rec_primary, _, _ = evaluate_model_rigor(
        model=model,
        partition=partition,
        device=device,
        batch_size=cnn_cfg.training.batch_size,
        policy=rigor_cfg.thresholds,
    )
    cat_type = rigor_cfg.category_type(object_name)
    pol_label = "inverted" if inverted else "standard"
    primary_regime = "pol_aug_std" if experiment_group == "pol_aug" else "native"

    primary_row = evaluation_record_to_flat_dict(
        dataset_name=cnn_cfg.dataset_name,
        object_name=object_name,
        category_type=cat_type,
        model_name=model_name,
        seed=seed,
        train_polarity="pol_aug_std" if experiment_group == "pol_aug" else pol_label,
        eval_polarity=pol_label,
        eval_regime=primary_regime,
        record=rec_primary,
        params=params,
        trainable_params=trainable,
        train_elapsed_s=train_res.train_elapsed_s,
        best_epoch=train_res.best_epoch,
        best_val_pr_auc=train_res.best_val_pr_auc,
        precision_digits=rigor_cfg.float_precision,
    )

    payload: dict[str, object] = {
        "experiment_group": experiment_group,
        "primary": primary_row,
    }

    if partition_inv is not None:
        rec_inv, _, _ = evaluate_model_rigor(
            model=model,
            partition=partition_inv,
            device=device,
            batch_size=cnn_cfg.training.batch_size,
            policy=rigor_cfg.thresholds,
            precomputed_unguarded_cal=rec_primary.unguarded_cal,
            precomputed_guarded_cal=rec_primary.guarded_cal,
        )
        inv_row = evaluation_record_to_flat_dict(
            dataset_name=cnn_cfg.dataset_name,
            object_name=object_name,
            category_type=cat_type,
            model_name=model_name,
            seed=seed,
            train_polarity="pol_aug_std",
            eval_polarity="inverted",
            eval_regime="pol_aug_inv",
            record=rec_inv,
            params=params,
            trainable_params=trainable,
            train_elapsed_s=train_res.train_elapsed_s,
            best_epoch=train_res.best_epoch,
            best_val_pr_auc=train_res.best_val_pr_auc,
            precision_digits=rigor_cfg.float_precision,
        )
        payload["eval_inverted"] = inv_row

    if rigor_cfg.save_checkpoints:
        ckpt_out = cache_file.parent / f"checkpoint_seed_{seed}.pt"
        ckpt_out.parent.mkdir(parents=True, exist_ok=True)
        torch.save(train_res.best_state_dict, ckpt_out)

    _write_json(cache_file, payload)
    logger.info(
        "[%s] %s (%s, %s, seed=%d) [%s]: ROC=%.4f | PR=%.4f | F1@0.5=%.4f | F1_ung=%.4f | F1_guard=%.4f (th=%.2f) | T=%.1fs",
        experiment_group,
        cnn_cfg.dataset_name,
        object_name or "full",
        pol_label,
        seed,
        model_name,
        rec_primary.roc_auc,
        rec_primary.pr_auc,
        rec_primary.fixed_05.f1,
        rec_primary.val_f1_unguarded.f1,
        rec_primary.val_f1_guarded.f1,
        rec_primary.val_f1_guarded.threshold,
        train_res.train_elapsed_s,
    )
    return payload


def run_task2_pretrained(
    rigor_cfg: RigorCnnConfig,
    device: torch.device,
    overwrite: bool,
) -> list[dict[str, object]]:
    """Task 2: Fine-tune pretrained ImageNet MobileNetV3-Small across KSDD2 and MVTec-AD."""
    logger.info("Starting Task 2: Pretrained MobileNetV3-Small fine-tuning...")
    pre = rigor_cfg.pretrained
    rows: list[dict[str, object]] = []

    # 1. KolektorSDD2
    for pol in pre.kolektor_polarities:
        inv = pol.lower() == "inverted"
        cfg = build_base_cnn_config(rigor_cfg, "kolektorsdd2", inverted=inv, pretrained=True)
        for seed in pre.kolektor_seeds:
            cache_file = _run_cache_path(
                rigor_cfg, "pretrained", "kolektorsdd2", None, pre.model_name, inv, seed
            )
            if cache_file.is_file() and not overwrite:
                rows.append(dict(_read_json(cache_file)["primary"]))
                continue
            part = load_cnn_partition(cfg, object_name=None, seed=seed)
            res = _execute_single_training_run(
                rigor_cfg=rigor_cfg,
                experiment_group="pretrained",
                dataset_key="kolektorsdd2",
                object_name=None,
                model_name=pre.model_name,
                inverted=inv,
                seed=seed,
                partition=part,
                device=device,
                pretrained=True,
                overwrite=overwrite,
            )
            rows.append(dict(res["primary"]))

    # 2. MVTec-AD
    mv_cfg_std = build_base_cnn_config(rigor_cfg, "mvtecad", inverted=False, pretrained=True)
    mv_cfg_inv = build_base_cnn_config(rigor_cfg, "mvtecad", inverted=True, pretrained=True)
    for inv, seeds_seq, cfg in (
        (False, pre.mvtec_standard_seeds, mv_cfg_std),
        (True, pre.mvtec_inverted_seeds, mv_cfg_inv),
    ):
        for seed in seeds_seq:
            for obj in cfg.subdatasets:
                cache_file = _run_cache_path(
                    rigor_cfg, "pretrained", "mvtecad", obj, pre.model_name, inv, seed
                )
                if cache_file.is_file() and not overwrite:
                    rows.append(dict(_read_json(cache_file)["primary"]))
                    continue
                part = load_cnn_partition(cfg, object_name=obj, seed=seed)
                res = _execute_single_training_run(
                    rigor_cfg=rigor_cfg,
                    experiment_group="pretrained",
                    dataset_key="mvtecad",
                    object_name=obj,
                    model_name=pre.model_name,
                    inverted=inv,
                    seed=seed,
                    partition=part,
                    device=device,
                    pretrained=True,
                    overwrite=overwrite,
                )
                rows.append(dict(res["primary"]))

    logger.info("Completed Task 2: %d pretrained MobileNetV3-Small runs.", len(rows))
    return rows


def _run_scratch_sweep_group(
    rigor_cfg: RigorCnnConfig,
    dataset_key: str,
    object_name: str | None,
    inverted: bool,
    seeds: Sequence[int],
    device: torch.device,
    overwrite: bool,
) -> list[dict[str, object]]:
    """Train all 7 scratch CNNs for a `(dataset, object, polarity, seeds)` group reusing each partition."""
    if not seeds:
        return []
    cfg = build_base_cnn_config(rigor_cfg, dataset_key, inverted=inverted, pretrained=False)
    rows: list[dict[str, object]] = []
    for seed in seeds:
        # Check if all 7 models are already cached before loading PNGs
        missing_any = any(
            not _run_cache_path(
                rigor_cfg, "multiseed", dataset_key, object_name, m, inverted, seed
            ).is_file()
            for m in rigor_cfg.scratch_models
        )
        part: CnnDatasetPartition | None = None
        if missing_any or overwrite:
            part = load_cnn_partition(cfg, object_name=object_name, seed=seed)

        for model_name in rigor_cfg.scratch_models:
            cache_file = _run_cache_path(
                rigor_cfg, "multiseed", dataset_key, object_name, model_name, inverted, seed
            )
            if cache_file.is_file() and not overwrite:
                rows.append(dict(_read_json(cache_file)["primary"]))
                continue
            assert part is not None
            res = _execute_single_training_run(
                rigor_cfg=rigor_cfg,
                experiment_group="multiseed",
                dataset_key=dataset_key,
                object_name=object_name,
                model_name=model_name,
                inverted=inverted,
                seed=seed,
                partition=part,
                device=device,
                pretrained=False,
                overwrite=overwrite,
            )
            rows.append(dict(res["primary"]))
    return rows


def run_task3_multiseed(
    rigor_cfg: RigorCnnConfig,
    device: torch.device,
    overwrite: bool,
) -> list[dict[str, object]]:
    """Task 3: Train all 7 scratch CNNs for seeds 43 & 44 (std KSDD2 + MVTec, inv KSDD2)."""
    logger.info("Starting Task 3: Multi-seed scratch CNN training...")
    ms = rigor_cfg.multiseed
    rows: list[dict[str, object]] = []

    rows.extend(
        _run_scratch_sweep_group(
            rigor_cfg, "kolektorsdd2", None, False, ms.kolektor_standard_seeds, device, overwrite
        )
    )
    rows.extend(
        _run_scratch_sweep_group(
            rigor_cfg, "kolektorsdd2", None, True, ms.kolektor_inverted_seeds, device, overwrite
        )
    )

    mv_cfg = build_base_cnn_config(rigor_cfg, "mvtecad", inverted=False, pretrained=False)
    for obj in mv_cfg.subdatasets:
        rows.extend(
            _run_scratch_sweep_group(
                rigor_cfg, "mvtecad", obj, False, ms.mvtec_standard_seeds, device, overwrite
            )
        )
        rows.extend(
            _run_scratch_sweep_group(
                rigor_cfg, "mvtecad", obj, True, ms.mvtec_inverted_seeds, device, overwrite
            )
        )

    logger.info("Completed Task 3: %d additional multi-seed scratch CNN runs.", len(rows))
    return rows


def run_task4_pol_aug(
    rigor_cfg: RigorCnnConfig,
    device: torch.device,
    overwrite: bool,
) -> list[dict[str, object]]:
    """Task 4: Train small_cnn & tiny_resnet with polarity-inversion augmentation and eval std+inv."""
    logger.info("Starting Task 4: Polarity-inversion augmentation CNN control...")
    pa = rigor_cfg.pol_aug
    rows: list[dict[str, object]] = []

    for ds_key, obj in _all_dataset_targets(rigor_cfg):
        cfg_std = build_base_cnn_config(rigor_cfg, ds_key, inverted=False, pretrained=False)
        cfg_inv = build_base_cnn_config(rigor_cfg, ds_key, inverted=True, pretrained=False)
        for seed in pa.seeds:
            missing_any = any(
                not _run_cache_path(
                    rigor_cfg, "pol_aug", ds_key, obj, m, False, seed
                ).is_file()
                for m in pa.models
            )
            part_std: CnnDatasetPartition | None = None
            part_inv: CnnDatasetPartition | None = None
            if missing_any or overwrite:
                part_std = load_cnn_partition(cfg_std, object_name=obj, seed=seed)
                part_inv = load_cnn_partition(cfg_inv, object_name=obj, seed=seed)

            for model_name in pa.models:
                cache_file = _run_cache_path(
                    rigor_cfg, "pol_aug", ds_key, obj, model_name, False, seed
                )
                if cache_file.is_file() and not overwrite:
                    cached = _read_json(cache_file)
                    rows.append(dict(cached["primary"]))
                    rows.append(dict(cached["eval_inverted"]))
                    continue
                assert part_std is not None and part_inv is not None
                res = _execute_single_training_run(
                    rigor_cfg=rigor_cfg,
                    experiment_group="pol_aug",
                    dataset_key=ds_key,
                    object_name=obj,
                    model_name=model_name,
                    inverted=False,
                    seed=seed,
                    partition=part_std,
                    device=device,
                    pretrained=False,
                    overwrite=overwrite,
                    polarity_flip_prob=pa.polarity_flip_prob,
                    partition_inv=part_inv,
                )
                rows.append(dict(res["primary"]))
                rows.append(dict(res["eval_inverted"]))

    logger.info("Completed Task 4: %d polarity-augmentation evaluation rows.", len(rows))
    return rows


def _aggregate_group_metrics(
    rows: Sequence[Mapping[str, object]],
    precision_digits: int = 6,
) -> dict[str, object]:
    """Compute mean, sd, and collapse totals across a homogeneous sequence of run rows."""
    agg: dict[str, object] = {"n_runs": len(rows)}
    for k in METRIC_KEYS_FOR_AGG:
        vals = [float(r[k]) for r in rows]
        m, s = _mean_sd(vals)
        agg[f"{k}_mean"] = round(m, precision_digits)
        agg[f"{k}_sd"] = round(s, precision_digits)
    for ck in COLLAPSE_COUNT_KEYS:
        agg[f"{ck}_count"] = sum(int(r[ck]) for r in rows)
    return agg


def _summarize_mvtec_macro_by_seed(
    rows: Sequence[Mapping[str, object]],
    precision_digits: int = 6,
) -> dict[str, object]:
    """Compute MVTec macro mean across categories first per seed, then mean +/- seed_sd, plus cat_sd."""
    by_seed: dict[int, list[Mapping[str, object]]] = {}
    by_cat: dict[str, list[Mapping[str, object]]] = {}
    for r in rows:
        by_seed.setdefault(int(r["seed"]), []).append(r)
        by_cat.setdefault(str(r["object_name"]), []).append(r)

    agg: dict[str, object] = {
        "n_runs": len(rows),
        "n_seeds": len(by_seed),
        "n_categories": len(by_cat),
    }
    for k in METRIC_KEYS_FOR_AGG:
        seed_means = [
            float(statistics.mean(float(r[k]) for r in s_rows))
            for _, s_rows in sorted(by_seed.items())
        ]
        cat_means = [
            float(statistics.mean(float(r[k]) for r in c_rows))
            for _, c_rows in sorted(by_cat.items())
        ]
        within_cat_sds = [
            (
                float(statistics.stdev(float(r[k]) for r in c_rows))
                if len(c_rows) >= 2
                else 0.0
            )
            for _, c_rows in sorted(by_cat.items())
        ]
        macro_mean, macro_seed_sd = _mean_sd(seed_means)
        _, cat_sd = _mean_sd(cat_means)
        mean_within_sd = float(statistics.mean(within_cat_sds)) if within_cat_sds else 0.0
        agg[f"{k}_mean"] = round(macro_mean, precision_digits)
        agg[f"{k}_seed_sd"] = round(macro_seed_sd, precision_digits)
        agg[f"{k}_cat_sd"] = round(cat_sd, precision_digits)
        agg[f"{k}_mean_within_cat_sd"] = round(mean_within_sd, precision_digits)

    for ck in COLLAPSE_COUNT_KEYS:
        agg[f"{ck}_count"] = sum(int(r[ck]) for r in rows)
    return agg


def _collect_cached_runs(run_dir: Path, include_inverted_eval: bool = False) -> list[dict[str, object]]:
    """Load all cached `seed_*.json` run files under `run_dir`."""
    rows: list[dict[str, object]] = []
    if not run_dir.is_dir():
        return rows
    for p in sorted(run_dir.rglob("seed_*.json")):
        payload = _read_json(p)
        if "primary" in payload:
            rows.append(dict(payload["primary"]))
        if include_inverted_eval and "eval_inverted" in payload:
            rows.append(dict(payload["eval_inverted"]))
    return rows


def aggregate_all_results(rigor_cfg: RigorCnnConfig) -> dict[str, object]:
    """Task 5: Aggregate all incremental caches into publication-ready CSV and JSON deliverables."""
    out_dir = rigor_cfg.results_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    prec = rigor_cfg.float_precision

    # 1. Task 1: seed42_thresholds_and_zeroshot.csv
    audit_path = out_dir / "runs" / "audit" / "seed42_audit_and_zeroshot.json"
    audit_payload: dict[str, object] = dict(_read_json(audit_path)) if audit_path.is_file() else {}
    audit_rows: list[dict[str, object]] = list(audit_payload.get("rows", []))
    if audit_rows:
        _write_csv(out_dir / "seed42_thresholds_and_zeroshot.csv", audit_rows)

    # 2. Task 2: pretrained_mobilenet_runs.csv + pretrained_mobilenet_summary.csv
    pre_rows = _collect_cached_runs(out_dir / "runs" / "pretrained")
    pre_summary_rows: list[dict[str, object]] = []
    if pre_rows:
        _write_csv(out_dir / "pretrained_mobilenet_runs.csv", pre_rows)
        # KolektorSDD2 per polarity
        for pol in ("standard", "inverted"):
            sub = [r for r in pre_rows if r["dataset_name"] == "KolektorSDD2" and r["train_polarity"] == pol]
            if sub:
                agg = _aggregate_group_metrics(sub, prec)
                pre_summary_rows.append(
                    {
                        "dataset_name": "KolektorSDD2",
                        "scope": "kolektorsdd2_agg",
                        "object_name": "full",
                        "category_type": "kolektorsdd2",
                        "train_polarity": pol,
                        "model_name": rigor_cfg.pretrained.model_name,
                        "n_seeds": len({int(r["seed"]) for r in sub}),
                        "n_categories": 1,
                        **{f"{k}_mean": agg[f"{k}_mean"] for k in METRIC_KEYS_FOR_AGG},
                        **{f"{k}_seed_sd": agg[f"{k}_sd"] for k in METRIC_KEYS_FOR_AGG},
                        **{f"{k}_cat_sd": 0.0 for k in METRIC_KEYS_FOR_AGG},
                        **{f"{ck}_count": agg[f"{ck}_count"] for ck in COLLAPSE_COUNT_KEYS},
                    }
                )
        # MVTec-AD per-category and macro scopes
        for pol in ("standard", "inverted"):
            mv_sub = [r for r in pre_rows if r["dataset_name"] == "mvtec-ad" and r["train_polarity"] == pol]
            if not mv_sub:
                continue
            for scope, cat_filter in (
                ("mvtec_all15_macro", None),
                ("mvtec_object10_macro", "object"),
                ("mvtec_texture5_macro", "texture"),
            ):
                f_rows = [r for r in mv_sub if cat_filter is None or r["category_type"] == cat_filter]
                if not f_rows:
                    continue
                m_agg = _summarize_mvtec_macro_by_seed(f_rows, prec)
                pre_summary_rows.append(
                    {
                        "dataset_name": "mvtec-ad",
                        "scope": scope,
                        "object_name": scope,
                        "category_type": cat_filter or "all",
                        "train_polarity": pol,
                        "model_name": rigor_cfg.pretrained.model_name,
                        "n_seeds": m_agg["n_seeds"],
                        "n_categories": m_agg["n_categories"],
                        **{f"{k}_mean": m_agg[f"{k}_mean"] for k in METRIC_KEYS_FOR_AGG},
                        **{f"{k}_seed_sd": m_agg[f"{k}_seed_sd"] for k in METRIC_KEYS_FOR_AGG},
                        **{f"{k}_cat_sd": m_agg[f"{k}_cat_sd"] for k in METRIC_KEYS_FOR_AGG},
                        **{f"{ck}_count": m_agg[f"{ck}_count"] for ck in COLLAPSE_COUNT_KEYS},
                    }
                )
            for obj in sorted({str(r["object_name"]) for r in mv_sub}):
                c_rows = [r for r in mv_sub if r["object_name"] == obj]
                c_agg = _aggregate_group_metrics(c_rows, prec)
                pre_summary_rows.append(
                    {
                        "dataset_name": "mvtec-ad",
                        "scope": "mvtec_category_agg",
                        "object_name": obj,
                        "category_type": rigor_cfg.category_type(obj),
                        "train_polarity": pol,
                        "model_name": rigor_cfg.pretrained.model_name,
                        "n_seeds": len({int(r["seed"]) for r in c_rows}),
                        "n_categories": 1,
                        **{f"{k}_mean": c_agg[f"{k}_mean"] for k in METRIC_KEYS_FOR_AGG},
                        **{f"{k}_seed_sd": c_agg[f"{k}_sd"] for k in METRIC_KEYS_FOR_AGG},
                        **{f"{k}_cat_sd": 0.0 for k in METRIC_KEYS_FOR_AGG},
                        **{f"{ck}_count": c_agg[f"{ck}_count"] for ck in COLLAPSE_COUNT_KEYS},
                    }
                )
        _write_csv(out_dir / "pretrained_mobilenet_summary.csv", pre_summary_rows)

    # 3. Task 3: Combine seed-42 native audit rows + multiseed (43, 44) runs
    ms_new_rows = _collect_cached_runs(out_dir / "runs" / "multiseed")
    seed42_native = [r for r in audit_rows if r["eval_regime"] == "native"]
    all_ms_rows = seed42_native + ms_new_rows
    ms_per_cat_rows: list[dict[str, object]] = []
    ms_summary_rows: list[dict[str, object]] = []
    if all_ms_rows:
        _write_csv(out_dir / "multiseed_cnn_runs.csv", all_ms_rows)
        # Per-category / per-dataset aggregation across seeds
        grouped_cat: dict[tuple[str, str, str, str, str], list[dict[str, object]]] = {}
        for r in all_ms_rows:
            key = (
                str(r["dataset_name"]),
                str(r["object_name"]),
                str(r["category_type"]),
                str(r["train_polarity"]),
                str(r["model_name"]),
            )
            grouped_cat.setdefault(key, []).append(r)
        for (ds_name, obj_name, cat_type, pol, model_name), grp in sorted(grouped_cat.items()):
            agg = _aggregate_group_metrics(grp, prec)
            ms_per_cat_rows.append(
                {
                    "dataset_name": ds_name,
                    "object_name": obj_name,
                    "category_type": cat_type,
                    "polarity": pol,
                    "model_name": model_name,
                    "n_seeds": len({int(r["seed"]) for r in grp}),
                    "seeds": ",".join(str(s) for s in sorted({int(r["seed"]) for r in grp})),
                    **{f"{k}_mean": agg[f"{k}_mean"] for k in METRIC_KEYS_FOR_AGG},
                    **{f"{k}_sd": agg[f"{k}_sd"] for k in METRIC_KEYS_FOR_AGG},
                    **{f"{ck}_count": agg[f"{ck}_count"] for ck in COLLAPSE_COUNT_KEYS},
                }
            )
        _write_csv(out_dir / "multiseed_cnn_per_category.csv", ms_per_cat_rows)

        # Macro summary across categories & seeds
        for model_name in rigor_cfg.scratch_models:
            for pol in ("standard", "inverted"):
                k_rows = [
                    r
                    for r in all_ms_rows
                    if r["dataset_name"] == "KolektorSDD2"
                    and r["train_polarity"] == pol
                    and r["model_name"] == model_name
                ]
                if k_rows:
                    agg = _aggregate_group_metrics(k_rows, prec)
                    ms_summary_rows.append(
                        {
                            "dataset_name": "KolektorSDD2",
                            "scope": "kolektorsdd2_3seed",
                            "polarity": pol,
                            "model_name": model_name,
                            "n_seeds": len({int(r["seed"]) for r in k_rows}),
                            "n_categories": 1,
                            **{f"{k}_mean": agg[f"{k}_mean"] for k in METRIC_KEYS_FOR_AGG},
                            **{f"{k}_seed_sd": agg[f"{k}_sd"] for k in METRIC_KEYS_FOR_AGG},
                            **{f"{k}_cat_sd": 0.0 for k in METRIC_KEYS_FOR_AGG},
                            **{f"{k}_mean_within_cat_sd": agg[f"{k}_sd"] for k in METRIC_KEYS_FOR_AGG},
                            **{f"{ck}_count": agg[f"{ck}_count"] for ck in COLLAPSE_COUNT_KEYS},
                        }
                    )

                mv_rows = [
                    r
                    for r in all_ms_rows
                    if r["dataset_name"] == "mvtec-ad"
                    and r["train_polarity"] == pol
                    and r["model_name"] == model_name
                ]
                if mv_rows:
                    for scope, cat_filter in (
                        ("mvtec_all15_macro", None),
                        ("mvtec_object10_macro", "object"),
                        ("mvtec_texture5_macro", "texture"),
                    ):
                        sub = [r for r in mv_rows if cat_filter is None or r["category_type"] == cat_filter]
                        if not sub:
                            continue
                        m_agg = _summarize_mvtec_macro_by_seed(sub, prec)
                        ms_summary_rows.append(
                            {
                                "dataset_name": "mvtec-ad",
                                "scope": scope,
                                "polarity": pol,
                                "model_name": model_name,
                                "n_seeds": m_agg["n_seeds"],
                                "n_categories": m_agg["n_categories"],
                                **{f"{k}_mean": m_agg[f"{k}_mean"] for k in METRIC_KEYS_FOR_AGG},
                                **{f"{k}_seed_sd": m_agg[f"{k}_seed_sd"] for k in METRIC_KEYS_FOR_AGG},
                                **{f"{k}_cat_sd": m_agg[f"{k}_cat_sd"] for k in METRIC_KEYS_FOR_AGG},
                                **{f"{k}_mean_within_cat_sd": m_agg[f"{k}_mean_within_cat_sd"] for k in METRIC_KEYS_FOR_AGG},
                                **{f"{ck}_count": m_agg[f"{ck}_count"] for ck in COLLAPSE_COUNT_KEYS},
                            }
                        )
        _write_csv(out_dir / "multiseed_cnn_summary.csv", ms_summary_rows)

    # 4. Task 4: polarity_aug_control.csv
    pol_aug_rows = _collect_cached_runs(out_dir / "runs" / "pol_aug", include_inverted_eval=True)
    if pol_aug_rows:
        _write_csv(out_dir / "polarity_aug_control.csv", pol_aug_rows)

    # 5. Master summary JSON: cnn_rigor_summary.json
    summary_json: dict[str, object] = {
        "environment": {
            "python": platform.python_version(),
            "platform": platform.platform(),
            "torch": str(torch.__version__),
            "cuda_available": torch.cuda.is_available(),
            "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        },
        "config_path": str(rigor_cfg.config_path),
        "task1_audit": {
            "n_rows": len(audit_rows),
            "parity_max_diff": audit_payload.get("parity_max_diff", {}),
            "native_seed42_summary": _summarize_audit_slices(audit_rows, "native", prec),
            "zeroshot_std_to_inv_summary": _summarize_audit_slices(audit_rows, "zeroshot_std_to_inv", prec),
        },
        "task2_pretrained_mobilenetv3": {
            "learning_rate": rigor_cfg.pretrained.learning_rate,
            "n_runs": len(pre_rows),
            "summary_rows": pre_summary_rows,
        },
        "task3_multiseed_scratch": {
            "n_total_runs": len(all_ms_rows),
            "n_new_runs_43_44": len(ms_new_rows),
            "summary_rows": ms_summary_rows,
        },
        "task4_polarity_aug_control": {
            "n_eval_rows": len(pol_aug_rows),
            "summary": _summarize_pol_aug(pol_aug_rows, audit_rows, rigor_cfg.pol_aug.models, prec),
        },
    }
    _write_json(out_dir / "cnn_rigor_summary.json", summary_json)
    logger.info("Saved aggregated CNN rigor summaries to %s", out_dir)
    return summary_json


def _summarize_audit_slices(
    audit_rows: Sequence[Mapping[str, object]],
    eval_regime: str,
    precision_digits: int,
) -> dict[str, object]:
    """Summarize seed-42 audit rows by dataset/polarity/model for JSON overview."""
    sub = [r for r in audit_rows if r["eval_regime"] == eval_regime]
    if not sub:
        return {}
    out: dict[str, object] = {}
    for ds_name in ("KolektorSDD2", "mvtec-ad"):
        for eval_pol in ("standard", "inverted"):
            ds_sub = [
                r for r in sub if r["dataset_name"] == ds_name and r["eval_polarity"] == eval_pol
            ]
            if not ds_sub:
                continue
            key = f"{ds_name}__{eval_pol}"
            by_model: dict[str, object] = {}
            for m_name in sorted({str(r["model_name"]) for r in ds_sub}):
                m_rows = [r for r in ds_sub if r["model_name"] == m_name]
                by_model[m_name] = _aggregate_group_metrics(m_rows, precision_digits)
            out[key] = {
                "overall": _aggregate_group_metrics(ds_sub, precision_digits),
                "by_model": by_model,
            }
    return out


def _summarize_pol_aug(
    pol_aug_rows: Sequence[Mapping[str, object]],
    audit_rows: Sequence[Mapping[str, object]],
    models: Sequence[str],
    precision_digits: int,
) -> dict[str, object]:
    """Summarize polarity-augmentation controls side-by-side against standard & zero-shot seed-42 baselines."""
    if not pol_aug_rows:
        return {}
    out: dict[str, object] = {}
    for ds_name in ("KolektorSDD2", "mvtec-ad"):
        for model_name in models:
            entry: dict[str, object] = {}
            for tag, src_rows, cond_fn in (
                (
                    "baseline_std_to_std",
                    audit_rows,
                    lambda r: r["eval_regime"] == "native" and r["eval_polarity"] == "standard",
                ),
                (
                    "baseline_zeroshot_std_to_inv",
                    audit_rows,
                    lambda r: r["eval_regime"] == "zeroshot_std_to_inv",
                ),
                (
                    "pol_aug_to_std",
                    pol_aug_rows,
                    lambda r: r["eval_polarity"] == "standard",
                ),
                (
                    "pol_aug_to_inv",
                    pol_aug_rows,
                    lambda r: r["eval_polarity"] == "inverted",
                ),
            ):
                sub = [
                    r
                    for r in src_rows
                    if r["dataset_name"] == ds_name and r["model_name"] == model_name and cond_fn(r)
                ]
                if sub:
                    entry[tag] = _aggregate_group_metrics(sub, precision_digits)
            out[f"{ds_name}__{model_name}"] = entry
    return out


def main(argv: list[str] | None = None, project_root: Path = PROJECT_ROOT) -> int:
    """Execute CNN rigor control pipeline."""
    configure_logging()
    parser = build_parser()
    args = parser.parse_args(argv)

    try:
        rigor_cfg = load_rigor_cnn_config(args.config, project_root)
        if args.device is not None:
            rigor_cfg = replace(rigor_cfg, device=args.device)

        device = select_device(rigor_cfg.device)
        logger.info("CNN rigor device: %s | task=%s | overwrite=%s", device, args.task, args.overwrite)

        if args.dry_run:
            run_dry_run(rigor_cfg, device)
            return 0

        if args.task in {"all", "audit"}:
            run_task1_audit(rigor_cfg, device, overwrite=args.overwrite)
        if args.task in {"all", "pretrained"}:
            run_task2_pretrained(rigor_cfg, device, overwrite=args.overwrite)
        if args.task in {"all", "multiseed"}:
            run_task3_multiseed(rigor_cfg, device, overwrite=args.overwrite)
        if args.task in {"all", "pol_aug"}:
            run_task4_pol_aug(rigor_cfg, device, overwrite=args.overwrite)
        if args.task in {"all", "aggregate", "audit", "pretrained", "multiseed", "pol_aug"}:
            aggregate_all_results(rigor_cfg)

        return 0
    except (OSError, ValueError, KeyError, RuntimeError) as exc:
        logger.error("CNN rigor pipeline error: %s", exc)
        raise SystemExit(f"error: {exc}") from exc


if __name__ == "__main__":
    raise SystemExit(main())
