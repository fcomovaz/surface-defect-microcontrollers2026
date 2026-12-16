"""Phase 5-Stat: Exact 3-seed (42, 43, 44) paired bootstrap (N=1,004 KSDD2, 2,000 resamples)
for ROC-AUC, PR-AUC (average precision), and FPR@90% recall comparing per-channel INT8
Tiny-ResNet-0.5x and Tiny-ResNet 64x64 against Std94 and Sobel94 MLP-16.

Reports both per-seed paired CIs (conditional on each trained seed) and 3-seed-averaged
paired CIs (resampling test images simultaneously across all 3 trained seeds), plus
PR-AUC decision-criterion sensitivity and screening pass-through rates at 90% recall.

Usage:
    .\.venv\Scripts\python.exe -m experiments.eval_3seed_paired_bootstrap
"""

from __future__ import annotations

import csv
from pathlib import Path

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score, roc_curve

PROJECT_ROOT = Path(__file__).resolve().parents[1]
Q2_DIR = PROJECT_ROOT / "results" / "rigor" / "q2_controls"
NPZ_PATH = Q2_DIR / "p4_3seed_ksdd2_probs.npz"
OUT_CSV = Q2_DIR / "p5_3seed_paired_bootstrap.csv"


def _fast_metrics(y: np.ndarray, scores: np.ndarray, target_rec: float = 0.90) -> tuple[float, float, float]:
    """Exact ROC-AUC, step-function AP (matching sklearn average_precision_score), and FPR@90%."""
    order = np.argsort(-scores, kind="mergesort")
    ys = y[order]
    ss = scores[order]
    # Handle ties identically to sklearn by keeping indices where score changes
    distinct = np.nonzero(np.diff(ss))[0]
    thresh_idx = np.r_[distinct, ys.size - 1]
    tps = np.cumsum(ys)[thresh_idx]
    fps = (1 + thresh_idx) - tps
    n_pos = float(tps[-1])
    n_neg = float(fps[-1])
    if n_pos == 0.0 or n_neg == 0.0:
        return 0.5, 0.0, 1.0
    tpr = tps / n_pos
    fpr = fps / n_neg
    # Exact trapezoidal ROC-AUC with (0,0) prepended
    tpr0 = np.r_[0.0, tpr]
    fpr0 = np.r_[0.0, fpr]
    auc = float(np.trapezoid(tpr0, fpr0)) if hasattr(np, "trapezoid") else float(np.trapz(tpr0, fpr0))
    # Exact sklearn average_precision_score = sum (R_n - R_{n-1}) * P_n
    prec = tps / (tps + fps)
    ap = float(np.sum(np.diff(tpr0) * prec))
    # Exact FPR at first operating point reaching target_rec
    idx = min(int(np.searchsorted(tpr0, target_rec, side="left")), len(fpr0) - 1)
    fpr90 = float(fpr0[idx])
    return auc, ap, fpr90


def _verify_against_sklearn(y: np.ndarray, p: np.ndarray) -> None:
    a1, ap1, f1 = _fast_metrics(y, p)
    a2 = float(roc_auc_score(y, p))
    ap2 = float(average_precision_score(y, p))
    fpr, tpr, _ = roc_curve(y, p)
    f2 = float(fpr[min(int(np.searchsorted(tpr, 0.90, side="left")), len(fpr) - 1)])
    assert abs(a1 - a2) < 1e-12, f"AUC mismatch: {a1} vs {a2}"
    assert abs(ap1 - ap2) < 1e-12, f"AP mismatch: {ap1} vs {ap2}"
    assert abs(f1 - f2) < 1e-12, f"FPR90 mismatch: {f1} vs {f2}"


def main() -> int:
    d = np.load(NPZ_PATH)
    y = d["y_test"].astype(np.int64)
    n = len(y)
    print(f"Loaded KSDD2 test set: N={n}, pos={int(y.sum())} ({100*y.mean():.2f}%), neg={int((y==0).sum())}", flush=True)

    # Verify fast exact metric implementation against sklearn to 1e-12
    for key in ("std94_mlp", "sobel94_mlp", "tiny_resnet_05x_64", "tiny_resnet_64"):
        _verify_against_sklearn(y, d[f"{key}_s42"])
    print("Verified _fast_metrics == sklearn to <1e-12 on all models.", flush=True)

    # Report 3-seed screening pass-through rate at 90% recall: (1 - FPR@90%) of good items auto-passed
    print("\n=== SCREENING PASS-THROUGH AT 90% RECALL (3-seed mean +/- SD) ===")
    for key in ("std94_mlp", "sobel94_mlp", "ultra_tiny_64", "tiny_resnet_05x_64", "tiny_resnet_64"):
        aucs, aps, fprs = [], [], []
        for s in (42, 43, 44):
            a, ap, f = _fast_metrics(y, d[f"{key}_s{s}"])
            aucs.append(a); aps.append(ap); fprs.append(f)
        fpr_m, fpr_s = float(np.mean(fprs)), float(np.std(fprs, ddof=1))
        pass_m = 1.0 - fpr_m
        print(
            f"  {key:20s}: AUC={np.mean(aucs):.4f}+/-{np.std(aucs,ddof=1):.4f} | "
            f"PR={np.mean(aps):.4f}+/-{np.std(aps,ddof=1):.4f} | "
            f"FPR@90={fpr_m:.4f}+/-{fpr_s:.4f} | auto-pass good={100*pass_m:.1f}%",
            flush=True,
        )

    n_boot = 2000
    rng = np.random.default_rng(42)
    boot_idx = rng.integers(0, n, size=(n_boot, n))

    # Precompute all bootstrap metrics once per (model, seed) -> super fast!
    models = ("std94_mlp", "sobel94_mlp", "tiny_resnet_05x_64", "tiny_resnet_64")
    boot_cache: dict[tuple[str, int], tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
    for m in models:
        for s in (42, 43, 44):
            p = d[f"{m}_s{s}"]
            aucs = np.empty(n_boot)
            aps = np.empty(n_boot)
            fprs = np.empty(n_boot)
            for i in range(n_boot):
                idx = boot_idx[i]
                aucs[i], aps[i], fprs[i] = _fast_metrics(y[idx], p[idx])
            boot_cache[(m, s)] = (aucs, aps, fprs)
        print(f"  Bootstrapped {m} (3 seeds x {n_boot})", flush=True)

    rows = []
    print("\n=== PAIRED BOOTSTRAP (N=1,004, 2,000 resamples) ===")
    for cnn in ("tiny_resnet_05x_64", "tiny_resnet_64"):
        for x94 in ("std94_mlp", "sobel94_mlp"):
            print(f"\n[{cnn} - {x94}]")
            da_seeds, dp_seeds, df_seeds = [], [], []
            for s in (42, 43, 44):
                ca, cp, cf = boot_cache[(cnn, s)]
                xa, xp, xf = boot_cache[(x94, s)]
                da, dp, df = ca - xa, cp - xp, cf - xf
                da_seeds.append(da); dp_seeds.append(dp); df_seeds.append(df)
                row = {
                    "cnn": cnn, "x94": x94, "seed": str(s),
                    "d_auc_mean": round(float(da.mean()), 4),
                    "d_auc_lo": round(float(np.percentile(da, 2.5)), 4),
                    "d_auc_hi": round(float(np.percentile(da, 97.5)), 4),
                    "d_pr_mean": round(float(dp.mean()), 4),
                    "d_pr_lo": round(float(np.percentile(dp, 2.5)), 4),
                    "d_pr_hi": round(float(np.percentile(dp, 97.5)), 4),
                    "d_fpr90_mean": round(float(df.mean()), 4),
                    "d_fpr90_lo": round(float(np.percentile(df, 2.5)), 4),
                    "d_fpr90_hi": round(float(np.percentile(df, 97.5)), 4),
                }
                rows.append(row)
                print(
                    f"  seed {s}: dAUC={row['d_auc_mean']:+.4f} [{row['d_auc_lo']:+.4f}, {row['d_auc_hi']:+.4f}] | "
                    f"dPR={row['d_pr_mean']:+.4f} [{row['d_pr_lo']:+.4f}, {row['d_pr_hi']:+.4f}] | "
                    f"dFPR90={row['d_fpr90_mean']:+.4f} [{row['d_fpr90_lo']:+.4f}, {row['d_fpr90_hi']:+.4f}]",
                    flush=True,
                )

            # 3-seed averaged paired difference per bootstrap test-set resample
            da3 = np.mean(da_seeds, axis=0)
            dp3 = np.mean(dp_seeds, axis=0)
            df3 = np.mean(df_seeds, axis=0)
            row3 = {
                "cnn": cnn, "x94": x94, "seed": "3seed_avg",
                "d_auc_mean": round(float(da3.mean()), 4),
                "d_auc_lo": round(float(np.percentile(da3, 2.5)), 4),
                "d_auc_hi": round(float(np.percentile(da3, 97.5)), 4),
                "d_pr_mean": round(float(dp3.mean()), 4),
                "d_pr_lo": round(float(np.percentile(dp3, 2.5)), 4),
                "d_pr_hi": round(float(np.percentile(dp3, 97.5)), 4),
                "d_fpr90_mean": round(float(df3.mean()), 4),
                "d_fpr90_lo": round(float(np.percentile(df3, 2.5)), 4),
                "d_fpr90_hi": round(float(np.percentile(df3, 97.5)), 4),
            }
            rows.append(row3)
            print(
                f"  3-seed avg: dAUC={row3['d_auc_mean']:+.4f} [{row3['d_auc_lo']:+.4f}, {row3['d_auc_hi']:+.4f}] | "
                f"dPR={row3['d_pr_mean']:+.4f} [{row3['d_pr_lo']:+.4f}, {row3['d_pr_hi']:+.4f}] | "
                f"dFPR90={row3['d_fpr90_mean']:+.4f} [{row3['d_fpr90_lo']:+.4f}, {row3['d_fpr90_hi']:+.4f}]",
                flush=True,
            )

    with OUT_CSV.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print(f"\nSaved {OUT_CSV}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
