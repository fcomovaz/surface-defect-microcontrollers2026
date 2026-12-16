"""Phase 7A: 3-seed (42, 43, 44) asymmetric-activation INT8 PTQ probabilities,
operating-point metrics (ROC-AUC, PR-AUC, F1, FPR@90% recall), and paired bootstrap
(N=1,004 KSDD2, 2,000 resamples) for UltraTiny-64, Tiny-ResNet-0.5x-64, and Tiny-ResNet-64
versus Std94 and Sobel94 MLP-16.

Reuses the exact trained seed protocol (batch_size=16, patience=10, balanced CE, seeds 42-44)
and exact test-set resampling indices (rng=default_rng(42)) as eval_3seed_paired_bootstrap.py.

Usage:
    .\.venv\Scripts\python.exe -m experiments.eval_asym_bootstrap
"""

from __future__ import annotations

import csv
from dataclasses import replace
from pathlib import Path
import sys
import time
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
import torch

from configs.logging import configure_logging, logger
from experiments.eval_perchannel_and_resnet import (
    TinyResNetHalfCNN,
    _downsample_partition,
    _fold_all_bn,
    _sym_int8_per_channel_weight,
)
from experiments.eval_3seed_paired_bootstrap import NPZ_PATH, _fast_metrics
from experiments.eval_asymmetric_ptq import _asym_int8_fake_quant, _calc_asym_qparams
from src.models.cnn.architectures import create_model
from src.models.cnn.architectures.common import seed_everything, select_device
from src.models.cnn.data import CnnDatasetPartition, load_cnn_partition
from src.models.rigor_cnn import build_base_cnn_config, load_rigor_cnn_config, train_rigor_model

Q2_DIR = PROJECT_ROOT / "results" / "rigor" / "q2_controls"
OUT_NPZ = Q2_DIR / "p7_3seed_ksdd2_asym_probs.npz"
OUT_CSV = Q2_DIR / "p7_3seed_paired_bootstrap_asym.csv"


@torch.no_grad()
def _predict_asym_int8_probs(model: torch.nn.Module, part: CnnDatasetPartition, device: torch.device) -> np.ndarray:
    q_model = _fold_all_bn(model).to(device).eval()
    for mod in q_model.modules():
        if isinstance(mod, (torch.nn.Conv2d, torch.nn.Linear)):
            mod.weight.data.copy_(_sym_int8_per_channel_weight(mod.weight.data))

    x_tr = part.X_train
    in_scale, in_zp = _calc_asym_qparams(float(x_tr.min().item()), float(x_tr.max().item()))
    act_min: dict[str, float] = {}
    act_max: dict[str, float] = {}
    hooks, targets = [], []
    for name, mod in q_model.named_modules():
        if isinstance(mod, (torch.nn.Conv2d, torch.nn.ReLU, torch.nn.AdaptiveAvgPool2d)):
            targets.append((name, mod))
            def _mk(n: str):
                def _h(_m: Any, _i: Any, o: torch.Tensor) -> None:
                    t = o.detach()
                    lo, hi = float(t.min().item()), float(t.max().item())
                    if n not in act_min or lo < act_min[n]:
                        act_min[n] = lo
                    if n not in act_max or hi > act_max[n]:
                        act_max[n] = hi
                return _h
            hooks.append(mod.register_forward_hook(_mk(name)))

    for i in range(0, len(x_tr), 32):
        _ = q_model(_asym_int8_fake_quant(x_tr[i : i + 32].to(device), in_scale, in_zp))
    for h in hooks:
        h.remove()

    q_hooks = []
    for name, mod in targets:
        if name in act_min and name in act_max:
            sc, zp = _calc_asym_qparams(act_min[name], act_max[name])
            def _mq(s: float, z: int):
                return lambda _m, _i, o: _asym_int8_fake_quant(o, s, z)
            q_hooks.append(mod.register_forward_hook(_mq(sc, zp)))

    probs = []
    for i in range(0, len(part.X_test), 32):
        xb = _asym_int8_fake_quant(part.X_test[i : i + 32].to(device), in_scale, in_zp)
        probs.append(torch.softmax(q_model(xb), dim=1)[:, 1].cpu().numpy())
    for h in q_hooks:
        h.remove()
    return np.concatenate(probs, axis=0)


def main() -> int:
    configure_logging()
    t0 = time.perf_counter()
    device = select_device("cuda")
    rigor_cfg = load_rigor_cnn_config(PROJECT_ROOT / "configs" / "rigor" / "cnn_controls.toml", PROJECT_ROOT)
    kol_base = build_base_cnn_config(rigor_cfg, "kolektorsdd2", inverted=False, pretrained=False)
    kol_tuned = replace(kol_base, training=replace(kol_base.training, batch_size=16, early_stopping_patience=10))

    # Load existing x94 probabilities & y_test from p4_3seed_ksdd2_probs.npz
    base_npz = np.load(NPZ_PATH)
    y = base_npz["y_test"].astype(np.int64)
    n = len(y)
    saved: dict[str, np.ndarray] = {"y_test": y}
    for k in ("std94_mlp", "sobel94_mlp"):
        for s in (42, 43, 44):
            saved[f"{k}_s{s}"] = base_npz[f"{k}_s{s}"]

    specs = (
        ("ultra_tiny_64_asym", lambda: create_model("ultra_tiny", num_classes=2)),
        ("tiny_resnet_05x_64_asym", lambda: TinyResNetHalfCNN(num_classes=2)),
        ("tiny_resnet_64_asym", lambda: create_model("tiny_resnet", num_classes=2)),
    )

    for s in (42, 43, 44):
        part_64 = _downsample_partition(load_cnn_partition(kol_tuned, object_name=None, seed=s), 64)
        for tag, builder in specs:
            seed_everything(s)
            m = builder()
            train_rigor_model(m, part_64, kol_tuned, seed=s, device=device)
            p = _predict_asym_int8_probs(m, part_64, device)
            saved[f"{tag}_s{s}"] = p
            a, ap, fpr90 = _fast_metrics(y, p)
            logger.info("  %s seed %d: AUC=%.4f PR=%.4f FPR@90=%.4f", tag, s, a, ap, fpr90)

    np.savez_compressed(OUT_NPZ, **saved)
    logger.info("Saved %s in %.1fs", OUT_NPZ, time.perf_counter() - t0)

    # Report 3-seed summary
    print("\n=== ASYMMETRIC INT8 3-SEED OPERATING METRICS (KSDD2) ===")
    pt: dict[tuple[str, int], tuple[float, float, float]] = {}
    all_keys = ("std94_mlp", "sobel94_mlp", "ultra_tiny_64_asym", "tiny_resnet_05x_64_asym", "tiny_resnet_64_asym")
    for k in all_keys:
        aucs, aps, fprs = [], [], []
        for s in (42, 43, 44):
            res = _fast_metrics(y, saved[f"{k}_s{s}"])
            pt[(k, s)] = res
            aucs.append(res[0]); aps.append(res[1]); fprs.append(res[2])
        print(
            f"  {k:24s}: AUC={np.mean(aucs):.4f}+/-{np.std(aucs,ddof=1):.4f} | "
            f"PR={np.mean(aps):.4f}+/-{np.std(aps,ddof=1):.4f} | "
            f"FPR@90={np.mean(fprs):.4f}+/-{np.std(fprs,ddof=1):.4f} | "
            f"auto-pass={100*(1-np.mean(fprs)):.1f}%"
        )

    # Exact paired bootstrap (same rng=42, 2,000 resamples)
    n_boot = 2000
    rng = np.random.default_rng(42)
    boot_idx = rng.integers(0, n, size=(n_boot, n))
    boot_cache: dict[tuple[str, int], tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
    for k in ("std94_mlp", "sobel94_mlp", "tiny_resnet_05x_64_asym", "tiny_resnet_64_asym"):
        for s in (42, 43, 44):
            p = saved[f"{k}_s{s}"]
            aucs = np.empty(n_boot); aps = np.empty(n_boot); fprs = np.empty(n_boot)
            for i in range(n_boot):
                idx = boot_idx[i]
                aucs[i], aps[i], fprs[i] = _fast_metrics(y[idx], p[idx])
            boot_cache[(k, s)] = (aucs, aps, fprs)

    rows = []
    print("\n=== PAIRED BOOTSTRAP (ASYMMETRIC INT8 vs x94, POINT DIFF + 95% CI) ===")
    for cnn in ("tiny_resnet_05x_64_asym", "tiny_resnet_64_asym"):
        for x94 in ("std94_mlp", "sobel94_mlp"):
            da_s, dp_s, df_s = [], [], []
            pt_a, pt_p, pt_f = [], [], []
            for s in (42, 43, 44):
                pa = pt[(cnn, s)][0] - pt[(x94, s)][0]
                pp = pt[(cnn, s)][1] - pt[(x94, s)][1]
                pf = pt[(cnn, s)][2] - pt[(x94, s)][2]
                pt_a.append(pa); pt_p.append(pp); pt_f.append(pf)
                ca, cp, cf = boot_cache[(cnn, s)]
                xa, xp, xf = boot_cache[(x94, s)]
                da, dp, df = ca - xa, cp - xp, cf - xf
                da_s.append(da); dp_s.append(dp); df_s.append(df)
                rows.append({
                    "cnn": cnn, "x94": x94, "seed": str(s),
                    "d_auc_point": round(pa, 4), "d_auc_lo": round(float(np.percentile(da, 2.5)), 4), "d_auc_hi": round(float(np.percentile(da, 97.5)), 4),
                    "d_pr_point": round(pp, 4), "d_pr_lo": round(float(np.percentile(dp, 2.5)), 4), "d_pr_hi": round(float(np.percentile(dp, 97.5)), 4),
                    "d_fpr90_point": round(pf, 4), "d_fpr90_lo": round(float(np.percentile(df, 2.5)), 4), "d_fpr90_hi": round(float(np.percentile(df, 97.5)), 4),
                })
            da3 = np.mean(da_s, axis=0); dp3 = np.mean(dp_s, axis=0); df3 = np.mean(df_s, axis=0)
            row3 = {
                "cnn": cnn, "x94": x94, "seed": "3seed_avg",
                "d_auc_point": round(float(np.mean(pt_a)), 4), "d_auc_lo": round(float(np.percentile(da3, 2.5)), 4), "d_auc_hi": round(float(np.percentile(da3, 97.5)), 4),
                "d_pr_point": round(float(np.mean(pt_p)), 4), "d_pr_lo": round(float(np.percentile(dp3, 2.5)), 4), "d_pr_hi": round(float(np.percentile(dp3, 97.5)), 4),
                "d_fpr90_point": round(float(np.mean(pt_f)), 4), "d_fpr90_lo": round(float(np.percentile(df3, 2.5)), 4), "d_fpr90_hi": round(float(np.percentile(df3, 97.5)), 4),
            }
            rows.append(row3)
            print(
                f"  [{cnn} - {x94}] 3seed: "
                f"dAUC={row3['d_auc_point']:+.4f} [{row3['d_auc_lo']:+.4f}, {row3['d_auc_hi']:+.4f}] | "
                f"dPR={row3['d_pr_point']:+.4f} [{row3['d_pr_lo']:+.4f}, {row3['d_pr_hi']:+.4f}] | "
                f"dFPR90={row3['d_fpr90_point']:+.4f} [{row3['d_fpr90_lo']:+.4f}, {row3['d_fpr90_hi']:+.4f}] (seeds={[round(v,4) for v in pt_f]})"
            )

    with OUT_CSV.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    logger.info("Saved %s", OUT_CSV)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
