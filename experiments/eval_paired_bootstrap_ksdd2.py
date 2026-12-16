"""Paired bootstrap (N=1004 KSDD2, seed 42, 2000 resamples) and operating-point
metrics (FPR@90% recall, PR-AUC, precision@90% recall) comparing Std94/Sobel94 MLP-16
against per-channel INT8 Tiny-ResNet-0.5x 64x64 and Tiny-ResNet 64x64.

Usage:
    .\.venv\Scripts\python.exe -m experiments.eval_paired_bootstrap_ksdd2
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
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score, roc_curve
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
import torch

from configs.logging import configure_logging, logger
from experiments.eval_perchannel_and_resnet import (
    TinyResNetHalfCNN,
    _downsample_partition,
    _fold_all_bn,
    _sym_int8_fake_quant,
    _sym_int8_per_channel_weight,
)
from src.models.cnn.architectures import create_model
from src.models.cnn.architectures.common import seed_everything, select_device
from src.models.cnn.data import load_cnn_partition
from src.features.handcrafted_peers import compute_peer_descriptor_f64
from src.models.handcrafted_peers_eval import _load_paired_configs, build_partition_from_features, load_handcrafted_peers_config, load_metadata_and_images
from src.models.rigor_cnn import build_base_cnn_config, load_rigor_cnn_config, train_rigor_model


def _fpr_and_prec_at_recall(y_true: np.ndarray, y_prob: np.ndarray, target_rec: float = 0.90) -> tuple[float, float]:
    fpr, tpr, _ = roc_curve(y_true, y_prob)
    idx = int(np.searchsorted(tpr, target_rec, side="left"))
    idx = min(idx, len(fpr) - 1)
    fpr_val = float(fpr[idx])
    n_pos = int((y_true == 1).sum())
    n_neg = int((y_true == 0).sum())
    tp = float(tpr[idx]) * n_pos
    fp = fpr_val * n_neg
    prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    return fpr_val, prec


def _paired_bootstrap_auc(
    y_true: np.ndarray, p_a: np.ndarray, p_b: np.ndarray, n_boot: int = 2000, seed: int = 42
) -> tuple[float, float, float]:
    rng = np.random.default_rng(seed)
    n = len(y_true)
    diffs = np.empty(n_boot, dtype=np.float64)
    for i in range(n_boot):
        idx = rng.integers(0, n, size=n)
        yt = y_true[idx]
        if yt.min() == yt.max():
            diffs[i] = 0.0
        else:
            diffs[i] = roc_auc_score(yt, p_a[idx]) - roc_auc_score(yt, p_b[idx])
    return float(diffs.mean()), float(np.percentile(diffs, 2.5)), float(np.percentile(diffs, 97.5))


@torch.no_grad()
def _predict_int8_pc_probs(model: torch.nn.Module, part: Any, device: torch.device) -> np.ndarray:
    q_model = _fold_all_bn(model).to(device).eval()
    for mod in q_model.modules():
        if isinstance(mod, (torch.nn.Conv2d, torch.nn.Linear)):
            mod.weight.data.copy_(_sym_int8_per_channel_weight(mod.weight.data))
    x_tr = part.X_train
    in_scale = float(x_tr.abs().max().item()) / 127.0
    act_max: dict[str, float] = {}
    hooks = []
    targets = []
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


def main() -> int:
    configure_logging()
    device = select_device("cuda")
    rigor_cfg = load_rigor_cnn_config(PROJECT_ROOT / "configs" / "rigor" / "cnn_controls.toml", PROJECT_ROOT)
    peers_cfg = load_handcrafted_peers_config(PROJECT_ROOT / "configs" / "rigor" / "handcrafted_peers.toml", PROJECT_ROOT)
    cls_cfg, _ = _load_paired_configs(peers_cfg, "kolektorsdd2", "standard")
    kol_base = build_base_cnn_config(rigor_cfg, "kolektorsdd2", inverted=False, pretrained=False)
    kol_tuned = replace(kol_base, training=replace(kol_base.training, batch_size=16, early_stopping_patience=10))

    # 1. Exact Small-CNN param count
    n_small = sum(p.numel() for p in create_model("small_cnn", num_classes=2).parameters())
    print(f"Small-CNN exact params: {n_small}")

    # 2. Load KSDD2 seed-42 CNN partition (64x64) and train 3 INT8 CNNs
    part_64 = _downsample_partition(load_cnn_partition(kol_tuned, object_name=None, seed=42), 64)
    y_test = part_64.y_test.numpy()

    probs: dict[str, np.ndarray] = {}
    for tag, ctor in (
        ("ultra_tiny_64", lambda: create_model("ultra_tiny", num_classes=2)),
        ("tiny_resnet_05x_64", lambda: TinyResNetHalfCNN(num_classes=2)),
        ("tiny_resnet_64", lambda: create_model("tiny_resnet", num_classes=2)),
    ):
        seed_everything(42)
        m = ctor()
        train_rigor_model(m, part_64, kol_tuned, seed=42, device=device)
        probs[tag] = _predict_int8_pc_probs(m, part_64, device)

    # 3. Compute Std94 & Sobel94 MLP-16 probabilities on identical KSDD2 seed-42 test set
    df_meta, imgs = load_metadata_and_images(cls_cfg, kol_base)
    for op in ("std94", "sobel94"):
        X_all = np.vstack([compute_peer_descriptor_f64(im, op) for im in imgs])
        part_tab = build_partition_from_features(df_meta, X_all, cls_cfg, kol_base, object_name=None, seed=42, val_size_override=0.15)
        clf = Pipeline([
            ("scaler", StandardScaler()),
            ("mlp", MLPClassifier(hidden_layer_sizes=(16,), max_iter=500, random_state=42)),
        ])
        clf.fit(part_tab.X_train, part_tab.y_train)
        probs[f"{op}_mlp"] = clf.predict_proba(part_tab.X_test)[:, 1]
        assert np.array_equal(part_tab.y_test, y_test), "y_test mismatch!"

    print("\n=== OPERATING POINT METRICS (KSDD2 seed 42, N=1004) ===")
    op_rows = []
    for k, p in probs.items():
        auc = float(roc_auc_score(y_test, p))
        pr = float(average_precision_score(y_test, p))
        fpr90, prec90 = _fpr_and_prec_at_recall(y_test, p, 0.90)
        op_rows.append({"model": k, "roc_auc": round(auc, 4), "pr_auc": round(pr, 4), "fpr_at_90rec": round(fpr90, 4), "prec_at_90rec": round(prec90, 4)})
        print(f"  {k:20s}: AUC={auc:.4f} | PR-AUC={pr:.4f} | FPR@90%rec={fpr90:.4f} | Prec@90%rec={prec90:.4f}")

    print("\n=== PAIRED BOOTSTRAP (2000 resamples, N=1004, seed 42) ===")
    boot_rows = []
    for cnn_k in ("tiny_resnet_05x_64", "tiny_resnet_64"):
        for x_k in ("std94_mlp", "sobel94_mlp"):
            d_mean, lo, hi = _paired_bootstrap_auc(y_test, probs[cnn_k], probs[x_k])
            boot_rows.append({"cnn": cnn_k, "x94": x_k, "diff_mean": round(d_mean, 4), "ci_lo": round(lo, 4), "ci_hi": round(hi, 4)})
            print(f"  {cnn_k} - {x_k}: diff={d_mean:+.4f}, 95% CI=[{lo:+.4f}, {hi:+.4f}]")

    out_dir = PROJECT_ROOT / "results" / "rigor" / "q2_controls"
    with (out_dir / "p3_ksdd2_operating_and_bootstrap.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(op_rows[0].keys()))
        w.writeheader()
        w.writerows(op_rows)
    with (out_dir / "p3_ksdd2_paired_bootstrap.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(boot_rows[0].keys()))
        w.writeheader()
        w.writerows(boot_rows)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
