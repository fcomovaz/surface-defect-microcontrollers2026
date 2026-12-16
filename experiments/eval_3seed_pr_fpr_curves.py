"""Phase 4A: 3-seed (42-44) PR-AUC, FPR@90% recall, FPR-vs-Recall & PR curves,
and exact paired bootstrap (N=1004 KSDD2, seed 42, 2000 resamples) comparing
Std94/Sobel94 MLP-16 (exact regularized pipeline) against per-channel INT8
UltraTiny-64, Tiny-ResNet-0.5x-64, and Tiny-ResNet-64.

Usage:
    .\.venv\Scripts\python.exe -m experiments.eval_3seed_pr_fpr_curves
"""

from __future__ import annotations

import csv
from dataclasses import replace
from pathlib import Path
import sys
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
from sklearn.metrics import average_precision_score, precision_recall_curve, roc_auc_score, roc_curve
import torch

from configs.logging import configure_logging, logger
from experiments.eval_perchannel_and_resnet import (
    TinyResNetHalfCNN,
    _downsample_partition,
    _fold_all_bn,
    _sym_int8_fake_quant,
    _sym_int8_per_channel_weight,
)
from src.features.handcrafted_peers import compute_peer_descriptor_f64
from src.models.cnn.architectures import create_model
from src.models.cnn.architectures.common import seed_everything, select_device
from src.models.cnn.data import load_cnn_partition
from src.models.handcrafted_peers_eval import (
    _load_paired_configs,
    build_partition_from_features,
    load_handcrafted_peers_config,
    load_metadata_and_images,
)
from src.models.rigor_cnn import build_base_cnn_config, load_rigor_cnn_config, train_rigor_model
from src.models.rigor_tabular import build_seeded_classifier


def _fpr_at_recall(y_true: np.ndarray, y_prob: np.ndarray, target_rec: float = 0.90) -> float:
    fpr, tpr, _ = roc_curve(y_true, y_prob)
    idx = min(int(np.searchsorted(tpr, target_rec, side="left")), len(fpr) - 1)
    return float(fpr[idx])


@torch.no_grad()
def _predict_int8_pc_probs(model: torch.nn.Module, part: Any, device: torch.device) -> np.ndarray:
    q_model = _fold_all_bn(model).to(device).eval()
    for mod in q_model.modules():
        if isinstance(mod, (torch.nn.Conv2d, torch.nn.Linear)):
            mod.weight.data.copy_(_sym_int8_per_channel_weight(mod.weight.data))
    x_tr = part.X_train
    in_scale = float(x_tr.abs().max().item()) / 127.0
    act_max: dict[str, float] = {}
    hooks, targets = [], []
    for name, mod in q_model.named_modules():
        if isinstance(mod, (torch.nn.Conv2d, torch.nn.ReLU, torch.nn.AdaptiveAvgPool2d)):
            targets.append((name, mod))
            def _mk(n: str):
                def _h(_m, _i, o):
                    v = float(o.detach().abs().max().item())
                    if v > act_max.get(n, 0.0):
                        act_max[n] = v
                return _h
            hooks.append(mod.register_forward_hook(_mk(name)))
    for i in range(0, len(x_tr), 32):
        _ = q_model(_sym_int8_fake_quant(x_tr[i : i + 32].to(device), in_scale))
    for h in hooks:
        h.remove()
    q_hooks = []
    for name, mod in targets:
        s = act_max.get(name, 0.0) / 127.0
        if s > 0.0:
            def _mq(sc: float):
                return lambda _m, _i, o: _sym_int8_fake_quant(o, sc)
            q_hooks.append(mod.register_forward_hook(_mq(s)))
    probs = []
    for i in range(0, len(part.X_test), 32):
        xb = _sym_int8_fake_quant(part.X_test[i : i + 32].to(device), in_scale)
        probs.append(torch.softmax(q_model(xb), dim=1)[:, 1].cpu().numpy())
    for h in q_hooks:
        h.remove()
    return np.concatenate(probs, axis=0)


def _paired_bootstrap(
    y: np.ndarray, pa: np.ndarray, pb: np.ndarray, n_boot: int = 2000, seed: int = 42
) -> dict[str, float]:
    rng = np.random.default_rng(seed)
    n = len(y)
    d_auc, d_pr, d_fpr = np.empty(n_boot), np.empty(n_boot), np.empty(n_boot)
    for i in range(n_boot):
        idx = rng.integers(0, n, size=n)
        yt = y[idx]
        if yt.min() == yt.max():
            d_auc[i] = d_pr[i] = d_fpr[i] = 0.0
        else:
            d_auc[i] = roc_auc_score(yt, pa[idx]) - roc_auc_score(yt, pb[idx])
            d_pr[i] = average_precision_score(yt, pa[idx]) - average_precision_score(yt, pb[idx])
            d_fpr[i] = _fpr_at_recall(yt, pa[idx], 0.90) - _fpr_at_recall(yt, pb[idx], 0.90)
    return {
        "d_auc_mean": round(float(d_auc.mean()), 4),
        "d_auc_lo": round(float(np.percentile(d_auc, 2.5)), 4),
        "d_auc_hi": round(float(np.percentile(d_auc, 97.5)), 4),
        "d_pr_mean": round(float(d_pr.mean()), 4),
        "d_pr_lo": round(float(np.percentile(d_pr, 2.5)), 4),
        "d_pr_hi": round(float(np.percentile(d_pr, 97.5)), 4),
        "d_fpr90_mean": round(float(d_fpr.mean()), 4),
        "d_fpr90_lo": round(float(np.percentile(d_fpr, 2.5)), 4),
        "d_fpr90_hi": round(float(np.percentile(d_fpr, 97.5)), 4),
    }


def main() -> int:
    configure_logging()
    device = select_device("cuda")
    rigor_cfg = load_rigor_cnn_config(PROJECT_ROOT / "configs" / "rigor" / "cnn_controls.toml", PROJECT_ROOT)
    peers_cfg = load_handcrafted_peers_config(PROJECT_ROOT / "configs" / "rigor" / "handcrafted_peers.toml", PROJECT_ROOT)
    cls_cfg, _ = _load_paired_configs(peers_cfg, "kolektorsdd2", "standard")
    kol_base = build_base_cnn_config(rigor_cfg, "kolektorsdd2", inverted=False, pretrained=False)
    kol_tuned = replace(kol_base, training=replace(kol_base.training, batch_size=16, early_stopping_patience=10))

    seeds = (42, 43, 44)
    df_meta, imgs = load_metadata_and_images(cls_cfg, kol_base)
    x_feats = {op: np.vstack([compute_peer_descriptor_f64(im, op) for im in imgs]) for op in ("std94", "sobel94")}

    all_probs: dict[str, dict[int, np.ndarray]] = {
        k: {} for k in ("std94_mlp", "sobel94_mlp", "ultra_tiny_64", "tiny_resnet_05x_64", "tiny_resnet_64")
    }
    y_test_ref: np.ndarray | None = None
    summary_rows: list[dict[str, Any]] = []

    for seed in seeds:
        part_64 = _downsample_partition(load_cnn_partition(kol_tuned, object_name=None, seed=seed), 64)
        y_te = part_64.y_test.numpy()
        if y_test_ref is None:
            y_test_ref = y_te

        # Exact regularized MLP-16 for Std94 & Sobel94
        for op in ("std94", "sobel94"):
            pt = build_partition_from_features(df_meta, x_feats[op], cls_cfg, kol_base, object_name=None, seed=seed, val_size_override=0.15)
            clf = build_seeded_classifier("mlp_16_dot", cls_cfg, seed=seed)
            clf.fit(pt.X_train, pt.y_train)
            p = clf.predict_proba(pt.X_test)[:, 1]
            all_probs[f"{op}_mlp"][seed] = p
            summary_rows.append({
                "model": f"{op}_mlp", "seed": seed,
                "roc_auc": round(float(roc_auc_score(y_te, p)), 6),
                "pr_auc": round(float(average_precision_score(y_te, p)), 6),
                "fpr_at_90rec": round(_fpr_at_recall(y_te, p, 0.90), 6),
            })

        # 3 INT8 CNNs
        for tag, ctor in (
            ("ultra_tiny_64", lambda: create_model("ultra_tiny", num_classes=2)),
            ("tiny_resnet_05x_64", lambda: TinyResNetHalfCNN(num_classes=2)),
            ("tiny_resnet_64", lambda: create_model("tiny_resnet", num_classes=2)),
        ):
            seed_everything(seed)
            m = ctor()
            train_rigor_model(m, part_64, kol_tuned, seed=seed, device=device)
            p = _predict_int8_pc_probs(m, part_64, device)
            all_probs[tag][seed] = p
            summary_rows.append({
                "model": tag, "seed": seed,
                "roc_auc": round(float(roc_auc_score(y_te, p)), 6),
                "pr_auc": round(float(average_precision_score(y_te, p)), 6),
                "fpr_at_90rec": round(_fpr_at_recall(y_te, p, 0.90), 6),
            })

    out_dir = PROJECT_ROOT / "results" / "rigor" / "q2_controls"
    with (out_dir / "p4_3seed_ksdd2_operating.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(summary_rows[0].keys()))
        w.writeheader()
        w.writerows(summary_rows)

    # Save exact probability arrays for Fig 3 (3-seed ROC/FPR-vs-Recall & PR curves)
    npz_dict: dict[str, np.ndarray] = {"y_test": y_test_ref}
    for k, sdict in all_probs.items():
        for s, arr in sdict.items():
            npz_dict[f"{k}_s{s}"] = arr
    np.savez_compressed(out_dir / "p4_3seed_ksdd2_probs.npz", **npz_dict)

    # Paired bootstrap (seed 42, N=1004, 2000 resamples)
    boot_rows = []
    for cnn_k in ("tiny_resnet_05x_64", "tiny_resnet_64"):
        for x_k in ("std94_mlp", "sobel94_mlp"):
            res = _paired_bootstrap(y_test_ref, all_probs[cnn_k][42], all_probs[x_k][42])
            row = {"cnn": cnn_k, "x94": x_k, **res}
            boot_rows.append(row)
            print(f"BOOT {cnn_k} - {x_k}: {res}", flush=True)
    with (out_dir / "p4_paired_bootstrap_s42.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(boot_rows[0].keys()))
        w.writeheader()
        w.writerows(boot_rows)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
