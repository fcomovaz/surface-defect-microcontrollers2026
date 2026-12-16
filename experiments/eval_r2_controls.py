"""Phase 8: Reviewer-2 desktop controls (no microcontroller required).

1. Complete KSDD2 3-seed PR-AUC & FPR@90% recall for all 10 INT8 CNNs (Sym & Asym),
   Mean85, Small-CNN 128, and MobileNetV3-LP (eliminates all '---' cells in Table 4).
2. Asymmetric-activation INT8 PTQ control on MVTec AD (15 categories x 3 seeds)
   for the three live-deployed CNNs (UltraTiny 64, TR-0.5x 64, TR-64).
3. Epoch-budget control (40 vs 150 max epochs, patience 25) on small/hard MVTec AD
   categories (toothbrush, grid, capsule, carpet) for UltraTiny 64 and TR-64.
4. Horizontal-flip training augmentation control (hflip=true) for Std94 and Sobel94
   MLP-16 on KolektorSDD2 (3 seeds).

Usage (PowerShell from repository `code/` directory):
    .\\.venv\\Scripts\\python.exe -m experiments.eval_r2_controls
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
from sklearn.metrics import average_precision_score, roc_auc_score, roc_curve
import torch
from torch import nn

from configs.logging import configure_logging, logger
from experiments.eval_perchannel_and_resnet import (
    SPECS,
    _build_model,
    _downsample_partition,
    _evaluate_int8_ptq_per_channel,
    _fold_all_bn,
    _sym_int8_fake_quant,
    _sym_int8_per_channel_weight,
)
from experiments.eval_asymmetric_ptq import (
    _asym_int8_fake_quant,
    _calc_asym_qparams,
    evaluate_int8_ptq_asymmetric,
)
from experiments.eval_cpu_controls import _compute_mean94
from src.features.handcrafted_peers import compute_peer_descriptor_f64
from src.models.cnn.architectures import create_model
from src.models.cnn.architectures.common import seed_everything, select_device
from src.models.cnn.data import CnnDatasetPartition, load_cnn_partition
from src.models.handcrafted_peers_eval import (
    _load_paired_configs,
    build_partition_from_features,
    load_handcrafted_peers_config,
    load_metadata_and_images,
)
from src.models.rigor_cnn import (
    build_base_cnn_config,
    evaluate_model_rigor,
    load_rigor_cnn_config,
    train_rigor_model,
)
from src.models.rigor_tabular import build_seeded_classifier


def _write_csv(path: Path, rows: Sequence[Mapping[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        return
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


def _fpr_at_recall(y_true: np.ndarray, y_prob: np.ndarray, target_rec: float = 0.90) -> float:
    fpr, tpr, _ = roc_curve(y_true, y_prob)
    idx = min(int(np.searchsorted(tpr, target_rec, side="left")), len(fpr) - 1)
    return float(fpr[idx])


@torch.no_grad()
def _predict_probs_sym_and_asym(
    model: nn.Module,
    part: CnnDatasetPartition,
    device: torch.device,
    batch_size: int = 32,
) -> tuple[np.ndarray, np.ndarray]:
    """Return (p_test_sym, p_test_asym) under per-channel INT8 weights."""
    # Symmetric activations
    q_sym = _fold_all_bn(model).to(device).eval()
    for mod in q_sym.modules():
        if isinstance(mod, (nn.Conv2d, nn.Linear)):
            mod.weight.data.copy_(_sym_int8_per_channel_weight(mod.weight.data))
    x_tr = part.X_train
    in_scale_s = float(x_tr.abs().max().item()) / 127.0
    act_max_s: dict[str, float] = {}
    hooks_s, targets_s = [], []
    for name, mod in q_sym.named_modules():
        if isinstance(mod, (nn.Conv2d, nn.ReLU, nn.AdaptiveAvgPool2d)):
            targets_s.append((name, mod))
            def _mk_s(n: str):
                def _h(_m: nn.Module, _i: Any, o: torch.Tensor) -> None:
                    v = float(o.detach().abs().max().item())
                    if v > act_max_s.get(n, 0.0):
                        act_max_s[n] = v
                return _h
            hooks_s.append(mod.register_forward_hook(_mk_s(name)))
    for i in range(0, len(x_tr), batch_size):
        _ = q_sym(_sym_int8_fake_quant(x_tr[i : i + batch_size].to(device), in_scale_s))
    for h in hooks_s:
        h.remove()
    q_hooks_s = []
    for name, mod in targets_s:
        sc = act_max_s.get(name, 0.0) / 127.0
        if sc > 0.0:
            def _mq_s(s_val: float):
                return lambda _m, _i, o: _sym_int8_fake_quant(o, s_val)
            q_hooks_s.append(mod.register_forward_hook(_mq_s(sc)))
    p_sym_list = []
    for i in range(0, len(part.X_test), batch_size):
        xb = _sym_int8_fake_quant(part.X_test[i : i + batch_size].to(device), in_scale_s)
        p_sym_list.append(torch.softmax(q_sym(xb), dim=1)[:, 1].cpu().numpy())
    for h in q_hooks_s:
        h.remove()
    p_sym = np.concatenate(p_sym_list, axis=0)

    # Asymmetric activations
    q_asym = _fold_all_bn(model).to(device).eval()
    for mod in q_asym.modules():
        if isinstance(mod, (nn.Conv2d, nn.Linear)):
            mod.weight.data.copy_(_sym_int8_per_channel_weight(mod.weight.data))
    in_sc_a, in_zp_a = _calc_asym_qparams(float(x_tr.min().item()), float(x_tr.max().item()))
    act_min_a: dict[str, float] = {}
    act_max_a: dict[str, float] = {}
    hooks_a, targets_a = [], []
    for name, mod in q_asym.named_modules():
        if isinstance(mod, (nn.Conv2d, nn.ReLU, nn.AdaptiveAvgPool2d)):
            targets_a.append((name, mod))
            def _mk_a(n: str):
                def _h(_m: nn.Module, _i: Any, o: torch.Tensor) -> None:
                    od = o.detach()
                    lo, hi = float(od.min().item()), float(od.max().item())
                    if n not in act_min_a or lo < act_min_a[n]:
                        act_min_a[n] = lo
                    if n not in act_max_a or hi > act_max_a[n]:
                        act_max_a[n] = hi
                return _h
            hooks_a.append(mod.register_forward_hook(_mk_a(name)))
    for i in range(0, len(x_tr), batch_size):
        _ = q_asym(_asym_int8_fake_quant(x_tr[i : i + batch_size].to(device), in_sc_a, in_zp_a))
    for h in hooks_a:
        h.remove()
    q_hooks_a = []
    for name, mod in targets_a:
        if name in act_min_a and name in act_max_a:
            sc, zp = _calc_asym_qparams(act_min_a[name], act_max_a[name])
            def _mq_a(s_val: float, z_val: int):
                return lambda _m, _i, o: _asym_int8_fake_quant(o, s_val, z_val)
            q_hooks_a.append(mod.register_forward_hook(_mq_a(sc, zp)))
    p_asym_list = []
    for i in range(0, len(part.X_test), batch_size):
        xb = _asym_int8_fake_quant(part.X_test[i : i + batch_size].to(device), in_sc_a, in_zp_a)
        p_asym_list.append(torch.softmax(q_asym(xb), dim=1)[:, 1].cpu().numpy())
    for h in q_hooks_a:
        h.remove()
    p_asym = np.concatenate(p_asym_list, axis=0)
    return p_sym, p_asym


def run_part1_ksdd2_complete(
    device: torch.device,
    rigor_cfg: Any,
    peers_cfg: Any,
    out_dir: Path,
) -> None:
    """Compute complete 3-seed KSDD2 PR-AUC & FPR@90% for all 10 INT8 CNNs + Mean85 + Small-CNN."""
    t0 = time.perf_counter()
    seeds = (42, 43, 44)
    kol_base = build_base_cnn_config(rigor_cfg, "kolektorsdd2", inverted=False, pretrained=False)
    kol_tuned = replace(kol_base, training=replace(kol_base.training, batch_size=16, early_stopping_patience=10))
    cls_cfg, _ = _load_paired_configs(peers_cfg, "kolektorsdd2", "standard")

    rows: list[dict[str, Any]] = []

    # 1a. Mean85 (MLP-16)
    df_meta, imgs = load_metadata_and_images(cls_cfg, kol_base)
    x_mean85 = _compute_mean94(imgs, peers_cfg)[:, :85]
    for seed in seeds:
        pt = build_partition_from_features(df_meta, x_mean85, cls_cfg, kol_base, object_name=None, seed=seed, val_size_override=0.15)
        clf = build_seeded_classifier("mlp_16_dot", cls_cfg, seed=seed)
        clf.fit(pt.X_train, pt.y_train)
        p = clf.predict_proba(pt.X_test)[:, 1]
        rows.append({
            "model": "Mean85_mlp",
            "mode": "fp32",
            "seed": seed,
            "roc_auc": round(float(roc_auc_score(pt.y_test, p)), 6),
            "pr_auc": round(float(average_precision_score(pt.y_test, p)), 6),
            "fpr_at_90rec": round(_fpr_at_recall(pt.y_test, p, 0.90), 6),
        })

    # 1b. Preload KSDD2 CNN partitions
    cache = {s: load_cnn_partition(kol_tuned, object_name=None, seed=s) for s in seeds}

    # 1c. All 10 MCU INT8 CNNs (Sym & Asym)
    for spec in SPECS:
        for seed in seeds:
            seed_everything(seed)
            part = _downsample_partition(cache[seed], spec.img_size)
            y_te = part.y_test.numpy()
            model = _build_model(spec)
            train_rigor_model(model, part, kol_tuned, seed=seed, device=device)
            p_sym, p_asym = _predict_probs_sym_and_asym(model, part, device)
            for mode, p in (("sym_int8", p_sym), ("asym_int8", p_asym)):
                rows.append({
                    "model": spec.tag,
                    "mode": mode,
                    "seed": seed,
                    "roc_auc": round(float(roc_auc_score(y_te, p)), 6),
                    "pr_auc": round(float(average_precision_score(y_te, p)), 6),
                    "fpr_at_90rec": round(_fpr_at_recall(y_te, p, 0.90), 6),
                })
        logger.info("Part 1 completed %s", spec.tag)

    # 1d. Small-CNN 128 (FP32)
    for seed in seeds:
        seed_everything(seed)
        part = cache[seed]
        y_te = part.y_test.numpy()
        model = create_model("small_cnn", num_classes=2)
        train_rigor_model(model, part, kol_tuned, seed=seed, device=device)
        model.eval()
        probs = []
        with torch.no_grad():
            for i in range(0, len(part.X_test), 32):
                probs.append(torch.softmax(model(part.X_test[i : i + 32].to(device)), dim=1)[:, 1].cpu().numpy())
        p = np.concatenate(probs, axis=0)
        rows.append({
            "model": "small_cnn_128",
            "mode": "fp32",
            "seed": seed,
            "roc_auc": round(float(roc_auc_score(y_te, p)), 6),
            "pr_auc": round(float(average_precision_score(y_te, p)), 6),
            "fpr_at_90rec": round(_fpr_at_recall(y_te, p, 0.90), 6),
        })

    _write_csv(out_dir / "p8_ksdd2_complete_operating.csv", rows)
    logger.info("Part 1 finished in %.1fs (%d rows)", time.perf_counter() - t0, len(rows))


def run_part2_and_3_mvtec(
    device: torch.device,
    rigor_cfg: Any,
    out_dir: Path,
) -> None:
    """Part 2: Asym INT8 PTQ on MVTec AD (3 deployed CNNs x 15 cats x 3 seeds).
    Part 3: 40 vs 150 epochs control on 4 hardest/smallest MVTec categories."""
    t0 = time.perf_counter()
    seeds = (42, 43, 44)
    mv_base = build_base_cnn_config(rigor_cfg, "mvtecad", inverted=False, pretrained=False)
    categories = tuple(mv_base.subdatasets)
    mv_40 = replace(mv_base, training=replace(mv_base.training, batch_size=16, early_stopping_patience=10))
    mv_150 = replace(mv_base, training=replace(mv_base.training, epochs=150, batch_size=16, early_stopping_patience=25))

    cache: dict[tuple[str, int], CnnDatasetPartition] = {}
    for seed in seeds:
        for cat in categories:
            cache[(cat, seed)] = _downsample_partition(load_cnn_partition(mv_40, object_name=cat, seed=seed), 64)

    deployed_specs = [s for s in SPECS if s.tag in ("ultra_tiny_64x64", "tiny_resnet_64x64_w05", "tiny_resnet_64x64")]
    asym_rows: list[dict[str, Any]] = []
    for spec in deployed_specs:
        for cat in categories:
            for seed in seeds:
                seed_everything(seed)
                part = cache[(cat, seed)]
                model = _build_model(spec)
                train_rigor_model(model, part, mv_40, seed=seed, device=device)
                rec_fp32, _, _ = evaluate_model_rigor(model, part, device=device, batch_size=32, policy=rigor_cfg.thresholds)
                rec_sym = _evaluate_int8_ptq_per_channel(model, part, device=device, policy=rigor_cfg.thresholds, batch_size=32)
                rec_asym = evaluate_int8_ptq_asymmetric(model, part, device=device, policy=rigor_cfg.thresholds, batch_size=32)
                asym_rows.append({
                    "category": cat,
                    "model": spec.tag,
                    "seed": seed,
                    "fp32_roc_auc": round(rec_fp32.roc_auc, 6),
                    "sym_roc_auc": round(rec_sym.roc_auc, 6),
                    "asym_roc_auc": round(rec_asym.roc_auc, 6),
                    "sym_collapsed": int(rec_sym.val_f1_guarded.test_collapsed),
                    "asym_collapsed": int(rec_asym.val_f1_guarded.test_collapsed),
                })
        logger.info("Part 2 completed MVTec asym PTQ for %s", spec.tag)
    _write_csv(out_dir / "p8_mvtec_asym_ptq.csv", asym_rows)

    # Part 3: 150-epoch control on 4 smallest/hardest categories
    hard_cats = ("toothbrush", "grid", "capsule", "carpet")
    ep_specs = [s for s in SPECS if s.tag in ("ultra_tiny_64x64", "tiny_resnet_64x64")]
    ep_rows: list[dict[str, Any]] = []
    for spec in ep_specs:
        for cat in hard_cats:
            for seed in seeds:
                part = cache[(cat, seed)]
                for max_ep, cfg_ep in ((40, mv_40), (150, mv_150)):
                    seed_everything(seed)
                    model = _build_model(spec)
                    train_rigor_model(model, part, cfg_ep, seed=seed, device=device)
                    rec_fp32, _, _ = evaluate_model_rigor(model, part, device=device, batch_size=32, policy=rigor_cfg.thresholds)
                    rec_asym = evaluate_int8_ptq_asymmetric(model, part, device=device, policy=rigor_cfg.thresholds, batch_size=32)
                    ep_rows.append({
                        "category": cat,
                        "model": spec.tag,
                        "max_epochs": max_ep,
                        "seed": seed,
                        "fp32_roc_auc": round(rec_fp32.roc_auc, 6),
                        "asym_roc_auc": round(rec_asym.roc_auc, 6),
                    })
    _write_csv(out_dir / "p8_mvtec_epoch_control.csv", ep_rows)
    logger.info("Parts 2 & 3 finished in %.1fs", time.perf_counter() - t0)


def run_part4_x94_hflip(rigor_cfg: Any, peers_cfg: Any, out_dir: Path) -> None:
    """Test hflip=true training augmentation on Std94 and Sobel94 MLP-16 on KSDD2."""
    seeds = (42, 43, 44)
    kol_base = build_base_cnn_config(rigor_cfg, "kolektorsdd2", inverted=False, pretrained=False)
    cls_cfg, _ = _load_paired_configs(peers_cfg, "kolektorsdd2", "standard")
    df_meta, imgs = load_metadata_and_images(cls_cfg, kol_base)
    imgs_flip = imgs[:, :, ::-1].copy()

    rows: list[dict[str, Any]] = []
    for op in ("std94", "sobel94"):
        x_orig = np.vstack([compute_peer_descriptor_f64(im, op) for im in imgs])
        x_flip = np.vstack([compute_peer_descriptor_f64(im, op) for im in imgs_flip])
        for seed in seeds:
            pt_o = build_partition_from_features(df_meta, x_orig, cls_cfg, kol_base, object_name=None, seed=seed, val_size_override=0.15)
            pt_f = build_partition_from_features(df_meta, x_flip, cls_cfg, kol_base, object_name=None, seed=seed, val_size_override=0.15)
            # No aug
            clf_no = build_seeded_classifier("mlp_16_dot", cls_cfg, seed=seed)
            clf_no.fit(pt_o.X_train, pt_o.y_train)
            p_no = clf_no.predict_proba(pt_o.X_test)[:, 1]
            # With hflip aug (train + flipped train)
            X_aug = np.vstack([pt_o.X_train, pt_f.X_train])
            y_aug = np.concatenate([pt_o.y_train, pt_f.y_train])
            clf_fl = build_seeded_classifier("mlp_16_dot", cls_cfg, seed=seed)
            clf_fl.fit(X_aug, y_aug)
            p_fl = clf_fl.predict_proba(pt_o.X_test)[:, 1]

            for aug_name, p in (("none", p_no), ("hflip", p_fl)):
                rows.append({
                    "operator": op,
                    "aug": aug_name,
                    "seed": seed,
                    "roc_auc": round(float(roc_auc_score(pt_o.y_test, p)), 6),
                    "pr_auc": round(float(average_precision_score(pt_o.y_test, p)), 6),
                    "fpr_at_90rec": round(_fpr_at_recall(pt_o.y_test, p, 0.90), 6),
                })
    _write_csv(out_dir / "p8_x94_hflip_control.csv", rows)
    logger.info("Part 4 (x94 hflip) finished (%d rows)", len(rows))


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Phase 8: Reviewer-2 desktop controls.")
    p.add_argument("--parts", nargs="+", default=["1", "23", "4"], choices=["1", "23", "4"])
    return p


def main(argv: list[str] | None = None) -> int:
    configure_logging()
    args = build_parser().parse_args(argv)
    try:
        device = select_device("cuda")
        rigor_cfg = load_rigor_cnn_config(PROJECT_ROOT / "configs" / "rigor" / "cnn_controls.toml", PROJECT_ROOT)
        peers_cfg = load_handcrafted_peers_config(PROJECT_ROOT / "configs" / "rigor" / "handcrafted_peers.toml", PROJECT_ROOT)
        out_dir = PROJECT_ROOT / "results" / "rigor" / "q2_controls"
        if "4" in args.parts:
            run_part4_x94_hflip(rigor_cfg, peers_cfg, out_dir)
        if "1" in args.parts:
            run_part1_ksdd2_complete(device, rigor_cfg, peers_cfg, out_dir)
        if "23" in args.parts:
            run_part2_and_3_mvtec(device, rigor_cfg, out_dir)
        return 0
    except (OSError, ValueError, RuntimeError) as exc:
        logger.error("Phase 8 failed: %s", exc)
        raise SystemExit(f"error: {exc}") from exc


if __name__ == "__main__":
    raise SystemExit(main())
