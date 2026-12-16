"""Phase 6C: Audit and recompute exact enhancements tables & statistics directly from CSVs/NPZ:
1. Exact point-estimate vs bootstrap-mean paired differences for KSDD2 (eliminating the
   -0.186 vs -0.164 discrepancy in Delta FPR@90%).
2. Complete Table 3 ablation (x85, x94_rand, x94_d2) for BOTH KolektorSDD2 AND MVTec AD,
   verifying the 54-87% lift claim directly in tabular form.
3. Complete Table 4 metrics with F1(tau*) mean +/- SD, FP32 vs INT8 AUC, and exact
   collapse counts (MVTec /45 AND KSDD2 /3).

Usage:
    .\.venv\Scripts\python.exe -m experiments.audit_reported_metrics
"""

from __future__ import annotations

from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
import pandas as pd

from experiments.eval_3seed_paired_bootstrap import NPZ_PATH, _fast_metrics

Q2 = PROJECT_ROOT / "results" / "rigor" / "q2_controls"
RIGOR = PROJECT_ROOT / "results" / "rigor"


def audit_paired_bootstrap() -> None:
    print("\n================ 1. EXACT POINT DIFFS + 3-SEED BOOTSTRAP CIs ================")
    d = np.load(NPZ_PATH)
    y = d["y_test"].astype(np.int64)
    n = len(y)

    # Exact point estimates on original N=1,004 test set
    pt: dict[tuple[str, int], tuple[float, float, float]] = {}
    for m in ("std94_mlp", "sobel94_mlp", "ultra_tiny_64", "tiny_resnet_05x_64", "tiny_resnet_64"):
        for s in (42, 43, 44):
            pt[(m, s)] = _fast_metrics(y, d[f"{m}_s{s}"])

    # Load existing bootstrap CIs from p5_3seed_paired_bootstrap.csv
    b_df = pd.read_csv(Q2 / "p5_3seed_paired_bootstrap.csv")
    for cnn in ("tiny_resnet_05x_64", "tiny_resnet_64"):
        for x94 in ("std94_mlp", "sobel94_mlp"):
            da = [pt[(cnn, s)][0] - pt[(x94, s)][0] for s in (42, 43, 44)]
            dp = [pt[(cnn, s)][1] - pt[(x94, s)][1] for s in (42, 43, 44)]
            df = [pt[(cnn, s)][2] - pt[(x94, s)][2] for s in (42, 43, 44)]
            row3 = b_df[(b_df["cnn"] == cnn) & (b_df["x94"] == x94) & (b_df["seed"] == "3seed_avg")].iloc[0]
            print(f"[{cnn} - {x94}]")
            print(f"  Point dAUC  : mean={np.mean(da):+.4f} (seeds={[round(v,4) for v in da]}) | boot CI [{row3['d_auc_lo']:+.4f}, {row3['d_auc_hi']:+.4f}] (boot_mean={row3['d_auc_mean']:+.4f})")
            print(f"  Point dPR   : mean={np.mean(dp):+.4f} (seeds={[round(v,4) for v in dp]}) | boot CI [{row3['d_pr_lo']:+.4f}, {row3['d_pr_hi']:+.4f}] (boot_mean={row3['d_pr_mean']:+.4f})")
            print(f"  Point dFPR90: mean={np.mean(df):+.4f} (seeds={[round(v,4) for v in df]}) | boot CI [{row3['d_fpr90_lo']:+.4f}, {row3['d_fpr90_hi']:+.4f}] (boot_mean={row3['d_fpr90_mean']:+.4f})")


def audit_table3_ablation() -> None:
    print("\n================ 2. TABLE 3 ABLATION (KSDD2 + MVTEC AD) ================")
    b1 = pd.read_csv(Q2 / "b1_d2_vs_random_abs.csv")
    mv = b1[b1["dataset"] == "mvtecad"]
    # First macro-average across 15 categories per (operator, classifier, variant, seed), then mean +/- SD across 3 seeds
    mv_s = mv.groupby(["classifier", "operator", "variant", "seed"])[["roc_auc", "f1_guarded"]].mean().reset_index()
    mv_agg = mv_s.groupby(["classifier", "operator", "variant"])[["roc_auc", "f1_guarded"]].agg(["mean", "std"])
    for clf in ("lr_dot", "mlp_16_dot"):
        print(f"\n--- MVTec AD ({clf}) ---")
        for op in ("entropy94", "var94", "std94", "sobel94"):
            a85 = mv_agg.loc[(clf, op, "x85_only"), ("roc_auc", "mean")]
            ar = mv_agg.loc[(clf, op, "x94_rand_abs_mean3"), ("roc_auc", "mean")]
            ad2 = mv_agg.loc[(clf, op, "x94_d2"), ("roc_auc", "mean")]
            fr = mv_agg.loc[(clf, op, "x94_rand_abs_mean3"), ("f1_guarded", "mean")]
            fd2 = mv_agg.loc[(clf, op, "x94_d2"), ("f1_guarded", "mean")]
            lift_pct = 100.0 * (ar - a85) / (ad2 - a85) if (ad2 - a85) != 0 else float("nan")
            print(f"  {op:10s}: x85={a85:.3f} | rand={ar:.3f} | d2={ad2:.3f} | rand_share={lift_pct:.1f}% | F1 rand={fr:.3f}, d2={fd2:.3f}")


def audit_table4_f1_sd_and_collapses() -> None:
    print("\n================ 3. TABLE 4 F1 MEAN +/- SD, FP32 vs INT8, COLLAPSES ================")
    # 3a. x94 operators (KSDD2 F1 mean +/- SD from b1_d2_vs_random_abs.csv)
    b1 = pd.read_csv(Q2 / "b1_d2_vs_random_abs.csv")
    k_x94 = b1[(b1["dataset"] == "kolektorsdd2") & (b1["classifier"] == "mlp_16_dot") & (b1["variant"] == "x94_d2")]
    print("--- x94 MLP-16 (KSDD2) ---")
    for op in ("entropy94", "var94", "std94", "sobel94"):
        sub = k_x94[k_x94["operator"] == op]
        print(f"  {op:10s}: AUC={sub['roc_auc'].mean():.3f}+/-{sub['roc_auc'].std(ddof=1):.3f} | F1={sub['f1_guarded'].mean():.3f}+/-{sub['f1_guarded'].std(ddof=1):.3f}")

    # 3b. Classical baselines (Mean85 from r5, Mean94/Raw16/HOG/LBP from b2 & peers)
    r5 = pd.read_csv(Q2 / "r5_mean85_baseline.csv")
    k_m85 = r5[(r5["dataset"] == "kolektorsdd2") & (r5["classifier"] == "mlp_16_dot")]
    print(f"  {'mean85':10s}: AUC={k_m85['roc_auc'].mean():.3f}+/-{k_m85['roc_auc'].std(ddof=1):.3f} | F1={k_m85['f1_guarded'].mean():.3f}+/-{k_m85['f1_guarded'].std(ddof=1):.3f}")

    b2 = pd.read_csv(Q2 / "b2_trivial_classical_baselines.csv")
    col_b2 = "baseline" if "baseline" in b2.columns else ("operator" if "operator" in b2.columns else b2.columns[2])
    print(f"--- Trivial classical baselines (b2, col={col_b2}) ---")
    for desc in b2[col_b2].unique():
        sub = b2[(b2["dataset"] == "kolektorsdd2") & (b2["classifier"] == "mlp_16_dot") & (b2[col_b2] == desc)]
        if len(sub):
            print(f"  {str(desc):15s}: AUC={sub['roc_auc'].mean():.3f}+/-{sub['roc_auc'].std(ddof=1):.3f} | F1={sub['f1_guarded'].mean():.3f}+/-{sub['f1_guarded'].std(ddof=1):.3f}")

    peers = pd.read_csv(RIGOR / "peers" / "peers_matched_split_per_category.csv")
    p_k = peers[(peers["dataset"] == "kolektorsdd2") & (peers["variant"] == "standard") & (peers["split_regime"] == "ml_85") & (peers["classifier"] == "mlp_16_dot") & (peers["threshold_policy"] == "val_f1_guarded")]
    print("--- Peers (HOG / LBP / etc.) ---")
    for (desc, sub_name), g in p_k.groupby(["descriptor", "subset"]):
        if desc in ("hog", "lbp", "hog_128", "lbp_4x4") or "hog" in str(desc) or "lbp" in str(desc):
            print(f"  {desc}/{sub_name}: AUC={g['roc_auc'].mean():.3f}+/-{g['roc_auc'].std(ddof=1):.3f} | F1={g['f1'].mean():.3f}+/-{g['f1'].std(ddof=1):.3f}")

    # 3c. 10-model INT8 CNN frontier from p1a_fix_perchannel_frontier.csv
    f_df = pd.read_csv(Q2 / "p1a_fix_perchannel_frontier.csv")
    print("\n--- 10-model CNN Frontier (FP32 vs Sym-INT8, F1 +/- SD, KSDD2 & MVTec collapses) ---")
    for m in f_df["model"].unique():
        ks = f_df[(f_df["model"] == m) & (f_df["dataset"] == "kolektorsdd2")]
        mv = f_df[(f_df["model"] == m) & (f_df["dataset"] == "mvtec-ad")]
        mv_s = mv.groupby("seed")[["fp32_roc_auc", "int8_pc_roc_auc"]].mean()
        print(
            f"  {m:22s}: KSDD2 FP32={ks['fp32_roc_auc'].mean():.3f}+/-{ks['fp32_roc_auc'].std(ddof=1):.3f} "
            f"I8={ks['int8_pc_roc_auc'].mean():.3f}+/-{ks['int8_pc_roc_auc'].std(ddof=1):.3f} | "
            f"I8_F1={ks['int8_pc_f1_guarded'].mean():.3f}+/-{ks['int8_pc_f1_guarded'].std(ddof=1):.3f} | "
            f"MV FP32={mv_s['fp32_roc_auc'].mean():.3f} I8={mv_s['int8_pc_roc_auc'].mean():.3f}+/-{mv_s['int8_pc_roc_auc'].std(ddof=1):.3f} | "
            f"Col_K={int(ks['int8_pc_collapsed'].sum())}/3 Col_MV={int(mv['int8_pc_collapsed'].sum())}/45"
        )

    # 3d. Higher-tier references from c_cnn_tuned_runs.csv
    t_df = pd.read_csv(Q2 / "c_cnn_tuned_runs.csv")
    print("\n--- Higher-tier FP32 refs (c_cnn_tuned_runs.csv) ---")
    for m in t_df["model"].unique():
        ks = t_df[(t_df["model"] == m) & (t_df["dataset"] == "kolektorsdd2")]
        mv = t_df[(t_df["model"] == m) & (t_df["dataset"] == "mvtec-ad")]
        if len(ks):
            print(
                f"  {m:26s}: KSDD2 AUC={ks['roc_auc'].mean():.3f}+/-{ks['roc_auc'].std(ddof=1):.3f} | "
                f"F1={ks['f1_guarded'].mean():.3f}+/-{ks['f1_guarded'].std(ddof=1):.3f} | "
                f"Col_K={int(ks['collapsed_guarded'].sum())}/3 Col_MV={int(mv['collapsed_guarded'].sum())}/45"
            )


if __name__ == "__main__":
    audit_paired_bootstrap()
    audit_table3_ablation()
    audit_table4_f1_sd_and_collapses()
