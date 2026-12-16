"""Q2 rigor GPU CNN tuned controls on identical 3-seed splits (seeds 42-44).

Addresses small-sample batch-64 / high-LR fine-tuning collapse in the uniform recipe:
1. Scratch embedded CNNs (`ultra_tiny`, `tiny_resnet`, `small_cnn`) on MVTec AD with
   `batch_size=16`, `patience=10` (vs original `batch_size=64`).
2. ImageNet-pretrained `MobileNetV3-Small` on MVTec AD under two tuned transfer recipes:
   - `mobilenetv3_linear_probe`: frozen ImageNet backbone (eval-mode BN) + balanced L2 LR.
   - `mobilenetv3_ft_b16_lr2e4`: end-to-end fine-tuning with `batch_size=16`, `lr=2e-4`.
3. Lower-resolution `ultra_tiny_64x64` (64x64 input, 40 KB Q15 arena) on KolektorSDD2 & MVTec AD.

Usage (PowerShell from repository `code/` directory):
    .\\.venv\\Scripts\\python.exe -m experiments.eval_cnn_tuned
"""

from __future__ import annotations

import argparse
import csv
from dataclasses import replace
from pathlib import Path
import sys
import time
from typing import Any, Mapping, Sequence

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
import torch
import torch.nn.functional as F

from configs.logging import configure_logging, logger
from src.models.cnn.architectures import create_model
from src.models.cnn.architectures.common import seed_everything, select_device
from src.models.cnn.data import CnnDatasetPartition, load_cnn_partition
from src.models.rigor_cnn import (
    PretrainedMobileNetV3,
    RigorCnnConfig,
    build_base_cnn_config,
    evaluate_model_rigor,
    evaluate_probabilities,
    load_rigor_cnn_config,
    train_rigor_model,
)


def _write_csv(path: Path, rows: Sequence[Mapping[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        return
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


def _downsample_partition(part: CnnDatasetPartition, size: int) -> CnnDatasetPartition:
    """Area-downsample [N, 1, H, W] tensors in a partition to [N, 1, size, size]."""
    def _rs(t: torch.Tensor) -> torch.Tensor:
        if t.shape[0] == 0:
            return t
        return F.interpolate(t, size=(size, size), mode="area")

    return replace(
        part,
        X_train=_rs(part.X_train),
        X_val=_rs(part.X_val),
        X_test=_rs(part.X_test),
    )


@torch.no_grad()
def _extract_mobilenet_features(
    net: PretrainedMobileNetV3,
    x: torch.Tensor,
    device: torch.device,
    batch_size: int = 64,
) -> np.ndarray:
    """Extract frozen 576-D pooled features from ImageNet MobileNetV3-Small in eval mode."""
    net.eval()
    feats: list[np.ndarray] = []
    for i in range(0, len(x), batch_size):
        xb = x[i : i + batch_size].to(device)
        rgb = net.normalize_input(xb)
        h = net.network.features(rgb)
        h = net.network.avgpool(h)
        h = torch.flatten(h, 1)
        feats.append(h.cpu().numpy())
    return np.concatenate(feats, axis=0).astype(np.float64)


def _run_stage3_64x64(
    rigor_cfg: RigorCnnConfig,
    kol_tuned_scratch: Any,
    mv_tuned_scratch: Any,
    categories: tuple[str, ...],
    seeds: tuple[int, ...],
    device: torch.device,
) -> list[dict[str, Any]]:
    logger.info("Stage 3/3: UltraTiny-CNN 64x64 (batch=16, 3 seeds)...")
    rows: list[dict[str, Any]] = []
    for ds_name, cfg_t, objs in (
        ("kolektorsdd2", kol_tuned_scratch, (None,)),
        ("mvtec-ad", mv_tuned_scratch, categories),
    ):
        for obj in objs:
            for seed in seeds:
                seed_everything(seed)
                part = _downsample_partition(load_cnn_partition(cfg_t, object_name=obj, seed=seed), 64)
                model = create_model("ultra_tiny", num_classes=2)
                train_rigor_model(model, part, cfg_t, seed=seed, device=device)
                rec, _, _ = evaluate_model_rigor(
                    model, part, device=device, batch_size=32, policy=rigor_cfg.thresholds
                )
                rows.append(
                    {
                        "dataset": ds_name,
                        "category": "full" if obj is None else obj,
                        "model": "ultra_tiny_64x64_b16",
                        "seed": seed,
                        "roc_auc": round(rec.roc_auc, 6),
                        "pr_auc": round(rec.pr_auc, 6),
                        "f1_fixed_05": round(rec.fixed_05.f1, 6),
                        "f1_guarded": round(rec.val_f1_guarded.f1, 6),
                        "collapsed_fixed_05": int(rec.fixed_05.test_collapsed),
                        "collapsed_guarded": int(rec.val_f1_guarded.test_collapsed),
                    }
                )
    return rows


def run_tuned_controls(rigor_cfg: RigorCnnConfig, out_dir: Path, stage3_only: bool = False) -> None:
    device = select_device("cuda")
    logger.info("Running Q2 tuned CNN controls on device: %s", device)
    t0 = time.perf_counter()

    seeds = (42, 43, 44)
    mv_base = build_base_cnn_config(rigor_cfg, "mvtecad", inverted=False, pretrained=False)
    kol_base = build_base_cnn_config(rigor_cfg, "kolektorsdd2", inverted=False, pretrained=False)
    categories = tuple(mv_base.subdatasets)

    # Tuned training config: batch_size=16, patience=10
    mv_tuned_scratch = replace(
        mv_base,
        training=replace(mv_base.training, batch_size=16, early_stopping_patience=10),
    )
    kol_tuned_scratch = replace(
        kol_base,
        training=replace(kol_base.training, batch_size=16, early_stopping_patience=10),
    )
    mv_tuned_ft = replace(
        mv_base,
        training=replace(
            mv_base.training,
            batch_size=16,
            learning_rate=2e-4,
            early_stopping_patience=10,
        ),
    )

    rows: list[dict[str, Any]] = []
    out_csv = out_dir / "c_cnn_tuned_runs.csv"
    if stage3_only:
        if out_csv.exists():
            with out_csv.open("r", encoding="utf-8") as f:
                rows = [dict(r) for r in csv.DictReader(f) if r.get("model") != "ultra_tiny_64x64_b16"]
            logger.info("Loaded %d existing Stage 1-2 rows; running Stage 3 only.", len(rows))
        rows.extend(_run_stage3_64x64(rigor_cfg, kol_tuned_scratch, mv_tuned_scratch, categories, seeds, device))
        _write_csv(out_csv, rows)
        logger.info("Finished Stage 3 in %.1fs (total rows=%d)", time.perf_counter() - t0, len(rows))
        return

    # 1. Frozen ImageNet MobileNetV3-Small linear probe on MVTec AD + KolektorSDD2 (very fast)
    logger.info("Stage 1/3: MobileNetV3-Small frozen linear probe (3 seeds)...")
    probe_net = PretrainedMobileNetV3(
        num_classes=2,
        input_mean=mv_base.data.normalize_mean,
        input_std=mv_base.data.normalize_std,
        imagenet_mean=rigor_cfg.pretrained.imagenet_mean,
        imagenet_std=rigor_cfg.pretrained.imagenet_std,
        pretrained=True,
    ).to(device)
    probe_net.eval()

    for ds_name, base_cfg, objs in (
        ("kolektorsdd2", kol_base, (None,)),
        ("mvtec-ad", mv_base, categories),
    ):
        for obj in objs:
            for seed in seeds:
                part = load_cnn_partition(base_cfg, object_name=obj, seed=seed)
                x_tr = _extract_mobilenet_features(probe_net, part.X_train, device)
                x_va = _extract_mobilenet_features(probe_net, part.X_val, device)
                x_te = _extract_mobilenet_features(probe_net, part.X_test, device)
                y_tr = part.y_train.numpy()
                y_va = part.y_val.numpy()
                y_te = part.y_test.numpy()

                clf = Pipeline(
                    [
                        ("scaler", StandardScaler()),
                        ("lr", LogisticRegression(C=1.0, class_weight="balanced", solver="liblinear", random_state=seed)),
                    ]
                )
                clf.fit(x_tr, y_tr)
                p_va = clf.predict_proba(x_va)[:, 1]
                p_te = clf.predict_proba(x_te)[:, 1]
                rec = evaluate_probabilities(
                    y_val=y_va,
                    y_prob_val=p_va,
                    y_test=y_te,
                    y_prob_test=p_te,
                    policy=rigor_cfg.thresholds,
                    inference_elapsed_s=0.0,
                )
                rows.append(
                    {
                        "dataset": ds_name,
                        "category": "full" if obj is None else obj,
                        "model": "mobilenetv3_linear_probe",
                        "seed": seed,
                        "roc_auc": round(rec.roc_auc, 6),
                        "pr_auc": round(rec.pr_auc, 6),
                        "f1_fixed_05": round(rec.fixed_05.f1, 6),
                        "f1_guarded": round(rec.val_f1_guarded.f1, 6),
                        "collapsed_fixed_05": int(rec.fixed_05.test_collapsed),
                        "collapsed_guarded": int(rec.val_f1_guarded.test_collapsed),
                    }
                )
    del probe_net
    torch.cuda.empty_cache()
    logger.info("Stage 1 done in %.1fs", time.perf_counter() - t0)

    # 2. Tuned batch-16 scratch CNNs + tuned MobileNetV3-Small FT (lr=2e-4, batch=16) on MVTec AD
    logger.info("Stage 2/3: Tuned batch-16 CNNs + MobileNetV3 FT on MVTec AD (3 seeds x 15 cats)...")
    for model_tag in ("ultra_tiny_b16", "tiny_resnet_b16", "small_cnn_b16", "mobilenetv3_ft_b16_lr2e4"):
        t_m = time.perf_counter()
        for obj in categories:
            for seed in seeds:
                seed_everything(seed)
                if model_tag == "mobilenetv3_ft_b16_lr2e4":
                    part = load_cnn_partition(mv_tuned_ft, object_name=obj, seed=seed)
                    model: torch.nn.Module = PretrainedMobileNetV3(
                        num_classes=2,
                        input_mean=mv_tuned_ft.data.normalize_mean,
                        input_std=mv_tuned_ft.data.normalize_std,
                        imagenet_mean=rigor_cfg.pretrained.imagenet_mean,
                        imagenet_std=rigor_cfg.pretrained.imagenet_std,
                        pretrained=True,
                    )
                    train_rigor_model(model, part, mv_tuned_ft, seed=seed, device=device)
                    rec, _, _ = evaluate_model_rigor(
                        model, part, device=device, batch_size=32, policy=rigor_cfg.thresholds
                    )
                else:
                    arch = model_tag.replace("_b16", "")
                    part = load_cnn_partition(mv_tuned_scratch, object_name=obj, seed=seed)
                    model = create_model(arch, num_classes=2)
                    train_rigor_model(model, part, mv_tuned_scratch, seed=seed, device=device)
                    rec, _, _ = evaluate_model_rigor(
                        model, part, device=device, batch_size=32, policy=rigor_cfg.thresholds
                    )
                rows.append(
                    {
                        "dataset": "mvtec-ad",
                        "category": obj,
                        "model": model_tag,
                        "seed": seed,
                        "roc_auc": round(rec.roc_auc, 6),
                        "pr_auc": round(rec.pr_auc, 6),
                        "f1_fixed_05": round(rec.fixed_05.f1, 6),
                        "f1_guarded": round(rec.val_f1_guarded.f1, 6),
                        "collapsed_fixed_05": int(rec.fixed_05.test_collapsed),
                        "collapsed_guarded": int(rec.val_f1_guarded.test_collapsed),
                    }
                )
        _write_csv(out_dir / "c_cnn_tuned_runs.csv", rows)
        logger.info("Finished %s in %.1fs", model_tag, time.perf_counter() - t_m)

    # 3. Lower-resolution UltraTiny-CNN at 64x64 (40 KB Q15 arena) on KolektorSDD2 + MVTec AD
    rows.extend(_run_stage3_64x64(rigor_cfg, kol_tuned_scratch, mv_tuned_scratch, categories, seeds, device))

    _write_csv(out_dir / "c_cnn_tuned_runs.csv", rows)
    logger.info("Finished ALL Q2 tuned GPU CNN controls in %.1fs", time.perf_counter() - t0)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run Q2 tuned GPU CNN controls.")
    parser.add_argument("--config", type=Path, default=Path("configs/rigor/cnn_controls.toml"))
    parser.add_argument("--output-dir", type=Path, default=Path("results/rigor/q2_controls"))
    parser.add_argument("--stage3-only", action="store_true", help="Keep Stage 1-2 CSV and run Stage 3 only.")
    args = parser.parse_args(argv)
    configure_logging()
    rigor_cfg = load_rigor_cnn_config(args.config, PROJECT_ROOT)
    out_dir = args.output_dir if args.output_dir.is_absolute() else (PROJECT_ROOT / args.output_dir).resolve()
    run_tuned_controls(rigor_cfg, out_dir, stage3_only=bool(args.stage3_only))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
