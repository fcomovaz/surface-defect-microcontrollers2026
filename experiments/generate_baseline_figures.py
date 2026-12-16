"""Generate updated publication figures for baseline (unified x94 framework, peers, and 3+1 CNNs).

Usage (PowerShell from repository `code/` directory):
    .\\.venv\\Scripts\\python.exe -m experiments.generate_baseline_figures
"""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.gridspec import GridSpec
import numpy as np
import pandas as pd
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from configs.logging import configure_logging, logger
from src.features.entropy_maps import compute_entropy_features
from src.features.asymmetry_maps import compute_asymmetry_for_grid
from src.features.handcrafted_peers import compute_peer_descriptor_f64
from src.visualization.sci_plots import PALETTES

# Editorial palette from sci_plots.py
C_NAVY = PALETTES["editorial"][0]      # #1F4E79
C_TERRA = PALETTES["editorial"][1]     # #B85042
C_GREEN = PALETTES["editorial"][2]     # #2E7D5B
C_OCHRE = PALETTES["editorial"][3]     # #C98A2E
C_PLUM = PALETTES["editorial"][4]      # #6B4C7A
C_TEAL = PALETTES["editorial"][5]      # #2A8C82
C_SLATE = PALETTES["editorial"][6]     # #5C6B73


def _apply_rcparams() -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 8.5,
            "axes.titlesize": 9.2,
            "axes.titleweight": "bold",
            "axes.labelsize": 8.5,
            "xtick.labelsize": 7.8,
            "ytick.labelsize": 7.8,
            "legend.fontsize": 7.6,
            "figure.titlesize": 10.5,
            "figure.titleweight": "bold",
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.alpha": 0.25,
            "grid.linestyle": "--",
            "savefig.dpi": 300,
            "savefig.bbox": "tight",
        }
    )


def _load_gray(path: Path) -> np.ndarray:
    if not path.is_file():
        raise FileNotFoundError(f"Missing image: {path}")
    return np.asarray(Image.open(path).convert("L"), dtype=np.uint8)


def _compute_entropy_x94_single(img: np.ndarray) -> np.ndarray:
    """Compute 94-dim entropy pyramid + D2 asymmetry vector for one [128, 128] uint8 image."""
    x85 = compute_entropy_features(img[None, :, :], grid_levels=(1, 2, 4, 8), bins=16)[0]
    offsets = {1: (0, 1), 2: (1, 5), 4: (5, 21), 8: (21, 85)}
    asym_vals: list[float] = []
    for g in (2, 4, 8):
        s, e = offsets[g]
        grid = x85[s:e].reshape(1, g, g)
        res = compute_asymmetry_for_grid(grid, kinds=("lr", "tb", "rot180"))
        for k in ("lr", "tb", "rot180"):
            asym_vals.append(float(res[k][0]))
    return np.concatenate([x85, np.array(asym_vals, dtype=np.float64)], axis=0)


def _plot_fig1_pyramid_framework(root: Path, out_path: Path) -> None:
    """Fig 1: Unified multiscale pyramid + D2 asymmetry framework across Entropy, Std, and Sobel."""
    good_dir = root / "data" / "preprocessed" / "mvtec-ad" / "bottle" / "test" / "good"
    good_path = good_dir / "014.png"
    if not good_path.is_file():
        good_path = sorted(good_dir.glob("*.png"))[0]
    def_path = root / "data" / "preprocessed" / "mvtec-ad" / "bottle" / "test" / "broken_large" / "003.png"

    img_good = _load_gray(good_path)
    img_def = _load_gray(def_path)

    ent_good = _compute_entropy_x94_single(img_good)
    ent_def = _compute_entropy_x94_single(img_def)
    std_good = compute_peer_descriptor_f64(img_good, "std94")[0]
    std_def = compute_peer_descriptor_f64(img_def, "std94")[0]
    sob_good = compute_peer_descriptor_f64(img_good, "sobel94")[0]
    sob_def = compute_peer_descriptor_f64(img_def, "sobel94")[0]

    # Slice 8x8 maps (indices 21..85) and x9 (indices 85..94)
    ent_map_def = ent_def[21:85].reshape(8, 8)
    std_map_def = std_def[21:85].reshape(8, 8)
    sob_map_def = sob_def[21:85].reshape(8, 8)

    # Load 3-seed KSDD2 ROC-AUC ablation (x85 vs content-masked random |.| vs D2 x94, Folded-LR)
    r1_df = pd.read_csv(root / "results" / "rigor" / "q2_controls" / "r1_ksdd2_content_masked_random.csv")
    lr_df = r1_df[r1_df["classifier"] == "lr_dot"].set_index("operator")
    op_keys = ["entropy94", "var94", "std94", "sobel94"]
    ops = ["Entropy", "Var", "Std", "Sobel ($L_1$)"]
    lr_x85 = [float(lr_df.loc[k, "auc_x85"]) for k in op_keys]
    lr_rnd = [float(lr_df.loc[k, "auc_rand_masked"]) for k in op_keys]
    lr_rnd_sd = [float(lr_df.loc[k, "auc_rand_pair_sd"]) for k in op_keys]
    lr_d2 = [float(lr_df.loc[k, "auc_d2"]) for k in op_keys]

    fig = plt.figure(figsize=(11.4, 6.4))
    gs = GridSpec(2, 4, figure=fig, height_ratios=[1.02, 1.08], hspace=0.40, wspace=0.40)

    # (a) Defect input + nested dyadic grid overlay (2x2 bold, 4x4 medium, 8x8 thin)
    ax_a = fig.add_subplot(gs[0, 0])
    ax_a.imshow(img_def, cmap="gray", vmin=0, vmax=255)
    for k in range(1, 8):
        pos = k * 16 - 0.5
        if k == 4:
            lw, col, alpha = 1.6, "#FFCC00", 0.95
        elif k % 2 == 0:
            lw, col, alpha = 1.0, "#66D9EF", 0.80
        else:
            lw, col, alpha = 0.55, "white", 0.55
        ax_a.axhline(pos, color=col, lw=lw, alpha=alpha)
        ax_a.axvline(pos, color=col, lw=lw, alpha=alpha)
    ax_a.set_title("(a) Input + Nested Grid")
    ax_a.set_xticks([])
    ax_a.set_yticks([])
    ax_a.set_xlabel("Yellow: $2\\times2$ | Cyan: $4\\times4$ | White: $8\\times8$", fontsize=7.2)

    # (b), (c), (d): 8x8 cell operator maps on the exact same grid
    for idx, (mat, title, cbar_lbl) in enumerate(
        [
            (ent_map_def, "(b) Operator 1: Entropy $E^{(8)}$", "Norm. $H$"),
            (std_map_def, "(c) Operator 2: Std $\\sigma^{(8)}$", "Norm. $\\sigma$"),
            (sob_map_def, "(d) Operator 3: Sobel $G^{(8)}_{L1}$", "Norm. $|G|$"),
        ],
        start=1,
    ):
        ax = fig.add_subplot(gs[0, idx])
        im = ax.imshow(mat, cmap="viridis", vmin=0.0, vmax=max(float(mat.max()), 1e-6))
        ax.set_title(title)
        ax.set_xticks([0, 2, 4, 6])
        ax.set_yticks([0, 2, 4, 6])
        ax.set_xlabel("Grid col $c$")
        if idx == 1:
            ax.set_ylabel("Grid row $r$")
        ax.grid(False)
        cb = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
        cb.set_label(cbar_lbl, fontsize=7.2)
        cb.ax.tick_params(labelsize=7.0)

    # (e) Multiscale D2 asymmetry lift (Defect - Normal) across 3 operators on bottle
    ax_e = fig.add_subplot(gs[1, 0:2])
    x9_labels = [
        "LR\n2×2", "TB\n2×2", "R180\n2×2",
        "LR\n4×4", "TB\n4×4", "R180\n4×4",
        "LR\n8×8", "TB\n8×8", "R180\n8×8",
    ]
    x = np.arange(9)
    w = 0.25
    # Normalize each operator's x9 defect lift by its 8x8 map max so scales are visually comparable,
    # OR plot raw Defect vs Normal delta (Defect - Normal) directly with dual clarity:
    d_ent = ent_def[85:94] - ent_good[85:94]
    d_std = std_def[85:94] - std_good[85:94]
    d_sob = sob_def[85:94] - sob_good[85:94]
    ax_e.bar(x - w, d_ent, width=w, color=C_NAVY, label="Entropy94 ($\\Delta A = A_{\\mathrm{def}} - A_{\\mathrm{good}}$)")
    ax_e.bar(x, d_std, width=w, color=C_GREEN, label="Std94 ($\\Delta A$)")
    ax_e.bar(x + w, d_sob, width=w, color=C_TERRA, label="Sobel94 ($\\Delta A$)")
    ax_e.axhline(0.0, color="black", lw=0.7)
    ax_e.set_xticks(x)
    ax_e.set_xticklabels(x9_labels, fontsize=7.3)
    ax_e.set_ylim(-0.015, 0.145)
    ax_e.set_ylabel("Asymmetry Increase ($A_{\\mathrm{def}} - A_{\\mathrm{good}}$)")
    ax_e.set_title("(e) $D_2$ Symmetry Breaking ($\\mathbf{x}_9$) on MVTec bottle")
    ax_e.legend(frameon=True, facecolor="white", framealpha=0.92, loc="upper right", fontsize=7.0)

    # (f) 3-seed KSDD2 ROC-AUC ablation: x85 vs content-masked random |.| vs D2 x94 (Folded-LR)
    ax_f = fig.add_subplot(gs[1, 2:4])
    xo = np.arange(len(ops))
    bw = 0.25
    ax_f.bar(xo - bw, lr_x85, width=bw, color="#8BA8C7", edgecolor=C_NAVY, lw=0.6, label="$\\mathbf{x}_{85}$ only")
    ax_f.bar(
        xo,
        lr_rnd,
        yerr=lr_rnd_sd,
        capsize=2.5,
        error_kw={"lw": 0.8, "ecolor": "#444444"},
        width=bw,
        color=C_OCHRE,
        label="$\\mathbf{x}_{94,\\mathrm{rand}}$ (masked $|\\cdot|$)",
    )
    ax_f.bar(xo + bw, lr_d2, width=bw, color=C_NAVY, label="$\\mathbf{x}_{94}$ ($D_2$ pairs)")

    for i in range(len(ops)):
        dlr = lr_d2[i] - lr_x85[i]
        ax_f.text(xo[i] + bw, lr_d2[i] + 0.012, f"+{dlr:.2f}", ha="center", va="bottom", fontsize=7.0, color=C_NAVY, fontweight="bold")

    ax_f.set_xticks(xo)
    ax_f.set_xticklabels(ops)
    ax_f.set_ylim(0.50, 0.96)
    ax_f.set_ylabel("KSDD2 3-Seed ROC-AUC (Folded-LR)")
    ax_f.set_title("(f) Pairwise Contrast Lift ($\\mathbf{x}_{85} \\to \\mathbf{x}_{94}$, KSDD2)")
    ax_f.legend(ncol=3, frameon=True, facecolor="white", framealpha=0.92, loc="upper left", fontsize=6.6)

    fig.suptitle("Unified Multiscale Pyramid ($\\mathbf{x}_{85}$) + $D_2$ Asymmetry ($\\mathbf{x}_9$) Framework Across Cell Operators", y=0.99)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path)
    plt.close(fig)
    logger.info("Saved Fig 1 -> %s", out_path)


def _plot_fig2_polarity_peers(root: Path, out_path: Path) -> None:
    """Fig 2: Polarity-inversion behavior under letterbox padding: Entropy94 vs peers vs CNNs."""
    std_path = root / "data" / "preprocessed" / "KolektorSDD2" / "test" / "defect" / "20042.png"
    inv_path = root / "data" / "preprocessed" / "KolektorSDD2-inverted" / "test" / "defect" / "20042.png"
    img_s = _load_gray(std_path)
    img_i = _load_gray(inv_path)

    d_ent = np.abs(_compute_entropy_x94_single(img_i)[21:85] - _compute_entropy_x94_single(img_s)[21:85]).reshape(8, 8)
    d_std = np.abs(compute_peer_descriptor_f64(img_i, "std94")[0, 21:85] - compute_peer_descriptor_f64(img_s, "std94")[0, 21:85]).reshape(8, 8)
    d_sob = np.abs(compute_peer_descriptor_f64(img_i, "sobel94")[0, 21:85] - compute_peer_descriptor_f64(img_s, "sobel94")[0, 21:85]).reshape(8, 8)

    pz = pd.read_csv(root / "results" / "rigor" / "peers" / "peers_zeroshot_polarity.csv")
    cz = pd.read_csv(root / "results" / "rigor" / "cnn" / "seed42_thresholds_and_zeroshot.csv")

    fig = plt.figure(figsize=(11.2, 6.2))
    gs = GridSpec(2, 4, figure=fig, height_ratios=[0.95, 1.15], hspace=0.40, wspace=0.35)

    # (a) Standard vs Inverted KSDD2 strip side-by-side inside gs[0, 0]
    ax_a = fig.add_subplot(gs[0, 0])
    combo = np.concatenate([img_s, np.full((128, 6), 128, dtype=np.uint8), img_i], axis=1)
    ax_a.imshow(combo, cmap="gray", vmin=0, vmax=255)
    ax_a.axvline(40, color="#FFCC00", lw=0.8, ls="--")
    ax_a.axvline(86, color="#FFCC00", lw=0.8, ls="--")
    ax_a.axvline(128 + 6 + 40, color="#FFCC00", lw=0.8, ls="--")
    ax_a.axvline(128 + 6 + 86, color="#FFCC00", lw=0.8, ls="--")
    ax_a.set_title("(a) KSDD2 Std (L) vs. Inv (R)")
    ax_a.set_xticks([])
    ax_a.set_yticks([])
    ax_a.set_xlabel("~82 total zero-pad cols stay 0 after $255-I$", fontsize=7.0)

    # (b)-(d) 8x8 absolute drift maps |M(I') - M(I)| for Entropy94, Std94, Sobel94
    vmax_shared = max(float(d_ent.max()), float(d_std.max()), float(d_sob.max()))
    for idx, (mat, ttl) in enumerate(
        [
            (d_ent, f"(b) Entropy $|\\Delta E^{{(8)}}|$ (max={d_ent.max():.3f})"),
            (d_std, f"(c) Std $|\\Delta \\sigma^{{(8)}}|$ (max={d_std.max():.3f})"),
            (d_sob, f"(d) Sobel $|\\Delta G^{{(8)}}|$ (max={d_sob.max():.3f})"),
        ],
        start=1,
    ):
        ax = fig.add_subplot(gs[0, idx])
        im = ax.imshow(mat, cmap="magma", vmin=0.0, vmax=vmax_shared)
        ax.set_title(ttl, fontsize=8.3)
        ax.set_xticks([0, 2, 4, 6])
        ax.set_yticks([0, 2, 4, 6])
        ax.set_xlabel("Grid col $c$")
        if idx == 1:
            ax.set_ylabel("Grid row $r$")
        ax.grid(False)
        cb = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
        cb.ax.tick_params(labelsize=6.8)

    # Bottom panels: Zero-shot Std -> Inv quantitative comparison (MLP-16 peers + 3 embedded CNNs)
    models = [
        ("Entropy94", "peer", "entropy94"),
        ("Var94", "peer", "var94"),
        ("Std94", "peer", "std94"),
        ("Sobel94", "peer", "sobel94"),
        ("UltraTiny", "cnn", "ultra_tiny"),
        ("Tiny-ResNet", "cnn", "tiny_resnet"),
        ("Small-CNN", "cnn", "small_cnn"),
    ]

    def _get_zs(ds: str, kind: str, key: str, metric: str) -> tuple[float, float]:
        if kind == "peer":
            ds_p = "kolektorsdd2" if ds == "ksdd2" else "mvtec-ad"
            sub = pz[(pz["descriptor"] == key) & (pz["dataset"] == ds_p) & (pz["classifier"] == "mlp_16_dot")]
            v_nat = float(sub.loc[sub["regime"] == "std_to_std", metric].iloc[0])
            v_inv = float(sub.loc[sub["regime"] == "std_to_inv", metric].iloc[0])
            return v_nat, v_inv
        ds_c = "KolektorSDD2" if ds == "ksdd2" else "mvtec-ad"
        sub = cz[(cz["dataset_name"] == ds_c) & (cz["model_name"] == key)]
        v_nat = float(sub.loc[sub["eval_regime"] == "native", metric].mean())
        v_inv = float(sub.loc[sub["eval_regime"] == "zeroshot_std_to_inv", metric].mean())
        return v_nat, v_inv

    for panel_idx, (ds_key, ttl) in enumerate(
        [
            ("ksdd2", "(e) KolektorSDD2 Zero-Shot (Std $\\to$ Inv): Padded Strips"),
            ("mvtec", "(f) MVTec AD All-15 Zero-Shot (Std $\\to$ Inv): Unpadded"),
        ]
    ):
        ax = fig.add_subplot(gs[1, panel_idx * 2 : panel_idx * 2 + 2])
        lbls = [m[0] for m in models]
        f1_nat, f1_inv, auc_inv = [], [], []
        for _, kind, key in models:
            fn, fi = _get_zs(ds_key, kind, key, "f1_guarded")
            _, ai = _get_zs(ds_key, kind, key, "roc_auc")
            f1_nat.append(fn)
            f1_inv.append(fi)
            auc_inv.append(ai)

        xp = np.arange(len(lbls))
        w = 0.27
        ax.bar(xp - w, f1_nat, width=w, color="#A8C0D6", edgecolor=C_NAVY, lw=0.6, label="Native F1 ($\\mathrm{Std}\\to\\mathrm{Std}$)")
        ax.bar(xp, f1_inv, width=w, color=C_NAVY, label="Zero-Shot F1 ($\\mathrm{Std}\\to\\mathrm{Inv}$)")
        ax.bar(xp + w, auc_inv, width=w, color=C_GREEN, alpha=0.85, label="Zero-Shot ROC-AUC ($\\mathrm{Std}\\to\\mathrm{Inv}$)")
        ax.axvline(3.5, color=C_SLATE, ls=":", lw=1.0)
        ax.set_xticks(xp)
        ax.set_xticklabels(lbls, rotation=22, ha="right", fontsize=7.5)
        ax.set_ylim(0.0, 1.02)
        ax.set_ylabel("Score (Seed 42, Guarded $\\tau^*_{\\mathrm{grd}}$)")
        ax.set_title(ttl)
        if panel_idx == 0:
            ax.legend(frameon=True, facecolor="white", framealpha=0.92, loc="upper right", fontsize=6.9)
            ax.annotate("Only Entropy94\nresists pad shift", xy=(0, f1_inv[0] + 0.02), xytext=(0.4, 0.90),
                        fontsize=7.0, fontweight="bold", color=C_NAVY,
                        arrowprops={"arrowstyle": "->", "color": C_NAVY, "lw": 0.9})
        else:
            ax.text(1.5, 0.94, "All 4 $\\mathbf{x}_{94}$ peers: 0/15 collapses", ha="center", fontsize=7.2, fontweight="bold", color=C_GREEN)
            ax.text(5.0, 0.94, "CNNs: 10–12/15\ncollapses", ha="center", fontsize=7.2, fontweight="bold", color=C_TERRA)

    fig.suptitle("Contrast-Polarity Inversion ($255-I$) Across Handcrafted Pyramid Peers and CNNs", y=0.99)
    fig.savefig(out_path)
    plt.close(fig)
    logger.info("Saved Fig 2 -> %s", out_path)


def _plot_fig3_peers_vs_cnns(root: Path, out_path: Path) -> None:
    """Fig 3: 3-seed controlled benchmark (4 handcrafted x94 peers vs 3 embedded + 1 desktop CNN)."""
    pm = pd.read_csv(root / "results" / "rigor" / "peers" / "peers_matched_split_summary.csv")
    tm = pd.read_csv(root / "results" / "rigor" / "tabular" / "matched_split_summary.csv")
    cm = pd.read_csv(root / "results" / "rigor" / "cnn" / "multiseed_cnn_summary.csv")
    pmob = pd.read_csv(root / "results" / "rigor" / "cnn" / "pretrained_mobilenet_summary.csv")
    um = pd.read_csv(root / "results" / "rigor" / "peers" / "peers_unsupervised_mvtec_official.csv")
    ut = pd.read_csv(root / "results" / "rigor" / "tabular" / "unsupervised_mvtec_official.csv")

    entries = [
        ("Entropy94\n(MLP-16)", "ent"),
        ("Std94\n(MLP-16)", "std94"),
        ("Sobel94\n(MLP-16)", "sobel94"),
        ("Var94\n(MLP-16)", "var94"),
        ("UltraTiny\nCNN", "ultra_tiny"),
        ("Tiny-\nResNet", "tiny_resnet"),
        ("Small-\nCNN", "small_cnn"),
        ("MobileNetV3\n(IN)", "mobilenetv3_pretrained"),
    ]

    def _fetch(ds: str, key: str) -> tuple[float, float, float, float, int]:
        """Return (f1_mean, f1_sd, auc_mean, auc_sd, collapses)."""
        if key == "ent":
            ds_t = "kolektorsdd2" if ds == "ksdd2" else "mvtec-ad"
            sl = "full" if ds == "ksdd2" else "all_15"
            r = tm[
                (tm["dataset"] == ds_t)
                & (tm["variant"] == "standard")
                & (tm["slice"] == sl)
                & (tm["split_regime"] == "ml_85")
                & (tm["classifier"] == "mlp_16_dot")
                & (tm["threshold_policy"] == "val_f1_guarded")
            ].iloc[0]
            return float(r["f1_mean"]), float(r["f1_seed_sd"]), float(r["roc_auc_mean"]), float(r["roc_auc_seed_sd"]), 0
        if key in ("var94", "std94", "sobel94"):
            ds_t = "kolektorsdd2" if ds == "ksdd2" else "mvtec-ad"
            sl = "full" if ds == "ksdd2" else "all_15"
            r = pm[
                (pm["descriptor"] == key)
                & (pm["subset"] == "x94_full")
                & (pm["dataset"] == ds_t)
                & (pm["variant"] == "standard")
                & (pm["slice"] == sl)
                & (pm["split_regime"] == "ml_85")
                & (pm["classifier"] == "mlp_16_dot")
                & (pm["threshold_policy"] == "val_f1_guarded")
            ].iloc[0]
            return float(r["f1_mean"]), float(r["f1_seed_sd"]), float(r["roc_auc_mean"]), float(r["roc_auc_seed_sd"]), 0
        if key == "mobilenetv3_pretrained":
            sc = "kolektorsdd2_agg" if ds == "ksdd2" else "mvtec_all15_macro"
            r = pmob[(pmob["scope"] == sc) & (pmob["train_polarity"] == "standard")].iloc[0]
            return (
                float(r["f1_guarded_mean"]),
                float(r["f1_guarded_seed_sd"]),
                float(r["roc_auc_mean"]),
                float(r["roc_auc_seed_sd"]),
                int(r["test_collapsed_guarded_count"]),
            )
        sc = "kolektorsdd2_3seed" if ds == "ksdd2" else "mvtec_all15_macro"
        r = cm[(cm["scope"] == sc) & (cm["polarity"] == "standard") & (cm["model_name"] == key)].iloc[0]
        return (
            float(r["f1_guarded_mean"]),
            float(r["f1_guarded_seed_sd"]),
            float(r["roc_auc_mean"]),
            float(r["roc_auc_seed_sd"]),
            int(r["test_collapsed_guarded_count"]),
        )

    # Official one-class x85 Mahalanobis ROC-AUC for the 4 handcrafted peers
    oneclass_auc = {
        "ent": float(ut[(ut["variant"] == "standard") & (ut["scorer"] == "mahalanobis_ledoit_wolf") & (ut["subset"] == "x85_only")]["roc_auc"].mean()),
        "std94": float(um[(um["descriptor"] == "std94") & (um["variant"] == "standard") & (um["subset"] == "x85_only")]["roc_auc"].mean()),
        "sobel94": float(um[(um["descriptor"] == "sobel94") & (um["variant"] == "standard") & (um["subset"] == "x85_only")]["roc_auc"].mean()),
        "var94": float(um[(um["descriptor"] == "var94") & (um["variant"] == "standard") & (um["subset"] == "x85_only")]["roc_auc"].mean()),
    }

    fig, axes = plt.subplots(1, 2, figsize=(11.2, 4.1), sharey=True)
    for ax, ds_key, ttl in [
        (axes[0], "mvtec", "(a) MVTec AD All-15 (Matched 85/15, 3 Seeds)"),
        (axes[1], "ksdd2", "(b) KolektorSDD2 Micro-Cracks (Matched 85/15, 3 Seeds)"),
    ]:
        x = np.arange(len(entries))
        w = 0.34
        f1s, f1_sds, aucs, auc_sds, cols = [], [], [], [], []
        for _, key in entries:
            f1, fsd, auc, asd, c = _fetch(ds_key, key)
            f1s.append(f1)
            f1_sds.append(fsd)
            aucs.append(auc)
            auc_sds.append(asd)
            cols.append(c)

        ax.bar(x - w / 2, f1s, width=w, yerr=f1_sds, capsize=2.5, color=C_NAVY, error_kw={"lw": 0.8}, label="Guarded F1 ($\\tau^*_{\\mathrm{grd}}$)")
        ax.bar(x + w / 2, aucs, width=w, yerr=auc_sds, capsize=2.5, color=C_GREEN, alpha=0.85, error_kw={"lw": 0.8}, label="ROC-AUC")

        if ds_key == "mvtec":
            oc_x = [0, 1, 2, 3]
            oc_y = [oneclass_auc[entries[i][1]] for i in oc_x]
            ax.scatter(oc_x, oc_y, marker="D", s=34, color=C_OCHRE, edgecolor="black", lw=0.6, zorder=5, label="One-Class $\\mathbf{x}_{85}$ ROC-AUC")
            for i, c in enumerate(cols):
                if c > 0:
                    ax.text(x[i] - w / 2, f1s[i] + f1_sds[i] + 0.025, f"{c}/45\ncol.", ha="center", va="bottom", fontsize=6.4, color=C_TERRA, fontweight="bold")
                else:
                    ax.text(x[i] - w / 2, f1s[i] + f1_sds[i] + 0.020, f"{f1s[i]:.2f}", ha="center", va="bottom", fontsize=6.6, color=C_NAVY)
        else:
            for i in range(len(entries)):
                ax.text(x[i] - w / 2, f1s[i] + f1_sds[i] + 0.018, f"{f1s[i]:.2f}", ha="center", va="bottom", fontsize=6.6, color=C_NAVY)

        ax.axvline(3.5, color=C_SLATE, ls=":", lw=1.0)
        ax.text(1.5, 0.99, "Zero-Heap $\\mathbf{x}_{94}$ Peers (MCU)", ha="center", va="top", fontsize=7.3, fontweight="bold", color=C_NAVY)
        ax.text(5.5, 0.99, "3 Embedded + 1 Desktop CNN", ha="center", va="top", fontsize=7.3, fontweight="bold", color=C_TERRA)
        ax.set_xticks(x)
        ax.set_xticklabels([e[0] for e in entries], fontsize=7.0)
        ax.set_ylim(0.0, 1.06)
        ax.set_title(ttl)

    axes[0].set_ylabel("Score (Mean $\\pm$ SD across Seeds 42–44)")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", bbox_to_anchor=(0.5, -0.06), ncol=3, frameon=True, facecolor="white", framealpha=0.95, fontsize=7.6)
    fig.suptitle("Accuracy–Stability Comparison: Matched-Grid Handcrafted $\\mathbf{x}_{94}$ Peers vs. Curated CNN Baselines", y=1.01)
    fig.savefig(out_path)
    plt.close(fig)
    logger.info("Saved Fig 3 -> %s", out_path)


def _plot_fig4_hw_cross_board(root: Path, out_path: Path) -> None:
    """Fig 4: Live 3-ISA latency inversion, ATmega328P SRAM wall, and live ESP32-CAM Pareto frontier."""
    peers_mcu = pd.read_csv(root / "results" / "rigor" / "peers" / "peers_c99_mcu_verification.csv")
    live_cam = pd.read_csv(root / "results" / "rigor" / "peers" / "hw_live_esp32cam.csv")
    live_c3 = pd.read_csv(root / "results" / "rigor" / "peers" / "hw_live_esp32c3.csv")
    live_nano = pd.read_csv(root / "results" / "rigor" / "peers" / "hw_live_nano.csv")

    def _live_ms(df: pd.DataFrame, desc: str, model: str) -> float:
        r = df[(df["descriptor"] == desc) & (df["model"] == model)].iloc[0]
        return float(r["t_total_ms_mean"])

    fig = plt.figure(figsize=(11.6, 5.4))
    gs = GridSpec(2, 2, figure=fig, width_ratios=[1.22, 1.0], height_ratios=[1.0, 1.0], hspace=0.42, wspace=0.28)

    # (a) Left full-height panel: Live Cross-ISA Q15 Latency (Folded-MLP-16 & UltraTiny-CNN)
    ax_a = fig.add_subplot(gs[:, 0])
    ops = ["Var94\n(MLP-16)", "Std94\n(MLP-16)", "Entropy94\n(MLP-16)", "Sobel94\n(MLP-16)", "UltraTiny\nCNN (Q15)"]
    cam_vals = [
        _live_ms(live_cam, "var94", "mlp_16_dot"),
        _live_ms(live_cam, "std94", "mlp_16_dot"),
        3.366,
        _live_ms(live_cam, "sobel94", "mlp_16_dot"),
        170.0,
    ]
    c3_vals = [
        _live_ms(live_c3, "var94", "mlp_16_dot"),
        _live_ms(live_c3, "std94", "mlp_16_dot"),
        _live_ms(live_c3, "entropy94", "mlp_16_dot"),
        _live_ms(live_c3, "sobel94", "mlp_16_dot"),
        np.nan,  # Arena alloc fail (160 KiB contiguous SRAM unavailable, 0 B PSRAM)
    ]
    avr_vals = [
        _live_ms(live_nano, "var94", "mlp_16_dot"),
        _live_ms(live_nano, "std94", "mlp_16_dot"),
        101.8,
        _live_ms(live_nano, "sobel94", "mlp_16_dot"),
        np.nan,  # Impossible (91x SRAM)
    ]

    y = np.arange(len(ops))
    h = 0.25
    ax_a.barh(y - h, cam_vals, height=h, color=C_NAVY, label="ESP32-CAM (Xtensa 240 MHz, +4 MB PSRAM)")
    ax_a.barh(y, np.nan_to_num(c3_vals, nan=0.0), height=h, color=C_TEAL, label="ESP32-C3 (RISC-V 160 MHz, 0 B PSRAM)")
    ax_a.barh(y + h, np.nan_to_num(avr_vals, nan=0.0), height=h, color=C_OCHRE, label="Arduino Nano/Uno (8-bit AVR 16 MHz, 2 KB SRAM)")

    ax_a.axvline(500.0, color=C_TERRA, ls="--", lw=1.2, label="Real-time target (500 ms)")
    ax_a.set_xscale("log")
    ax_a.set_xlim(0.5, 2200.0)
    ax_a.set_yticks(y)
    ax_a.set_yticklabels(ops, fontsize=7.8, fontweight="bold")
    ax_a.invert_yaxis()
    ax_a.axhline(3.5, color=C_SLATE, ls=":", lw=1.0)

    for i in range(len(ops)):
        ax_a.text(cam_vals[i] * 1.12, y[i] - h, f"{cam_vals[i]:.2f} ms" if cam_vals[i] < 10 else f"{cam_vals[i]:.1f} ms (PSRAM)",
                  va="center", ha="left", fontsize=6.6, color=C_NAVY, fontweight="bold")
        if not np.isnan(c3_vals[i]):
            note = "  (1.4× faster than CAM)" if i == 2 else ""
            ax_a.text(c3_vals[i] * 1.12, y[i], f"{c3_vals[i]:.2f} ms{note}",
                      va="center", ha="left", fontsize=6.6, color=C_TEAL, fontweight="bold")
        else:
            ax_a.text(0.62, y[i], "FAIL: 160 KB contiguous SRAM alloc (0 B PSRAM)",
                      va="center", ha="left", fontsize=6.5, color=C_TERRA, fontweight="bold")
        if not np.isnan(avr_vals[i]):
            note = "  (#1 on 8-bit)" if i == 2 else ""
            ax_a.text(avr_vals[i] * 1.12, y[i] + h, f"{avr_vals[i]:.1f} ms{note}",
                      va="center", ha="left", fontsize=6.6, color="#8A5A12", fontweight="bold")
        else:
            ax_a.text(0.62, y[i] + h, "NO FIT: 91× ATmega328P usable SRAM",
                      va="center", ha="left", fontsize=6.5, color=C_TERRA, fontweight="bold")

    ax_a.set_xlabel("Live On-Board Q15 Inference Latency (ms, log scale; 0 LSB parity)")
    ax_a.set_title("(a) Live Cross-ISA Q15 Latency & Ranking Inversion (AVR vs. RISC-V vs. Xtensa)")
    ax_a.legend(loc="upper center", bbox_to_anchor=(0.48, -0.14), ncol=1, frameon=True, facecolor="white", fontsize=6.9)

    # (b) Top-right: AVR ATmega328P SRAM vs 1792 B usable budget (peers) & CNN arena demand
    ax_b = fig.add_subplot(gs[0, 1])
    nano_p = peers_mcu[(peers_mcu["board_id"] == "nano") & (peers_mcu["model"] == "mlp_16_dot")].set_index("descriptor")
    bar_lbls = ["Var94", "Std94", "Sobel94", "Entropy94", "UltraTiny", "Tiny-ResNet", "Small-CNN"]
    ram_kb = [
        float(nano_p.loc["var94", "ram_used_bytes"]) / 1024.0,
        float(nano_p.loc["std94", "ram_used_bytes"]) / 1024.0,
        float(nano_p.loc["sobel94", "ram_used_bytes"]) / 1024.0,
        float(nano_p.loc["entropy94", "ram_used_bytes"]) / 1024.0,
        160.0,
        416.0,
        1056.0,
    ]
    bar_cols = [C_TEAL, C_GREEN, C_OCHRE, C_NAVY, C_TERRA, C_TERRA, C_TERRA]
    yb = np.arange(len(bar_lbls))
    ax_b.barh(yb, ram_kb, color=bar_cols, height=0.62)
    ax_b.axvline(1792.0 / 1024.0, color="black", ls="--", lw=1.1, label="ATmega328P usable SRAM (1.75 KB)")
    ax_b.set_xscale("log")
    ax_b.set_xlim(0.4, 5200.0)
    ax_b.set_yticks(yb)
    ax_b.set_yticklabels(bar_lbls, fontsize=7.6)
    ax_b.invert_yaxis()
    for i, val in enumerate(ram_kb):
        lbl_txt = f"{int(round(val * 1024))} B" if i < 4 else f"{int(val)} KB ({int(round(val / 1.75))}×)"
        ax_b.text(val * 1.15, i, lbl_txt, va="center", ha="left", fontsize=6.9, fontweight="bold", color=bar_cols[i])
    ax_b.set_xlabel("RAM / Q15 Activation Arena (KB, log scale)")
    ax_b.set_title("(b) SRAM Memory Wall: $\\mathbf{x}_{94}$ Peers vs. CNN Arenas")
    ax_b.legend(loc="upper right", fontsize=6.7, frameon=True, facecolor="white")

    # (c) Bottom-right: LIVE ESP32-CAM Q15 Latency vs KSDD2 3-seed ROC-AUC Pareto frontier
    ax_c = fig.add_subplot(gs[1, 1])
    pm = pd.read_csv(root / "results" / "rigor" / "peers" / "peers_matched_split_summary.csv")
    tm = pd.read_csv(root / "results" / "rigor" / "tabular" / "matched_split_summary.csv")
    cm = pd.read_csv(root / "results" / "rigor" / "cnn" / "multiseed_cnn_summary.csv")

    pts = [
        ("Var94", _live_ms(live_cam, "var94", "mlp_16_dot"), float(pm[(pm["descriptor"] == "var94") & (pm["subset"] == "x94_full") & (pm["dataset"] == "kolektorsdd2") & (pm["variant"] == "standard") & (pm["split_regime"] == "ml_85") & (pm["classifier"] == "mlp_16_dot") & (pm["threshold_policy"] == "val_f1_guarded")]["roc_auc_mean"].iloc[0]), C_TEAL, "s", (-16, -13)),
        ("Std94", _live_ms(live_cam, "std94", "mlp_16_dot"), float(pm[(pm["descriptor"] == "std94") & (pm["subset"] == "x94_full") & (pm["dataset"] == "kolektorsdd2") & (pm["variant"] == "standard") & (pm["split_regime"] == "ml_85") & (pm["classifier"] == "mlp_16_dot") & (pm["threshold_policy"] == "val_f1_guarded")]["roc_auc_mean"].iloc[0]), C_GREEN, "s", (6, 5)),
        ("Entropy94", 3.366, float(tm[(tm["dataset"] == "kolektorsdd2") & (tm["variant"] == "standard") & (tm["split_regime"] == "ml_85") & (tm["classifier"] == "mlp_16_dot") & (tm["threshold_policy"] == "val_f1_guarded")]["roc_auc_mean"].iloc[0]), C_NAVY, "D", (7, -6)),
        ("Sobel94", _live_ms(live_cam, "sobel94", "mlp_16_dot"), float(pm[(pm["descriptor"] == "sobel94") & (pm["subset"] == "x94_full") & (pm["dataset"] == "kolektorsdd2") & (pm["variant"] == "standard") & (pm["split_regime"] == "ml_85") & (pm["classifier"] == "mlp_16_dot") & (pm["threshold_policy"] == "val_f1_guarded")]["roc_auc_mean"].iloc[0]), C_OCHRE, "s", (7, 4)),
        ("UltraTiny-CNN", 170.0, float(cm[(cm["scope"] == "kolektorsdd2_3seed") & (cm["polarity"] == "standard") & (cm["model_name"] == "ultra_tiny")]["roc_auc_mean"].iloc[0]), C_TERRA, "o", (-36, -15)),
        ("Small-CNN", 8629.0, float(cm[(cm["scope"] == "kolektorsdd2_3seed") & (cm["polarity"] == "standard") & (cm["model_name"] == "small_cnn")]["roc_auc_mean"].iloc[0]), C_TERRA, "o", (-54, -12)),
        ("Tiny-ResNet", 8665.0, float(cm[(cm["scope"] == "kolektorsdd2_3seed") & (cm["polarity"] == "standard") & (cm["model_name"] == "tiny_resnet")]["roc_auc_mean"].iloc[0]), C_TERRA, "o", (-58, 5)),
    ]
    for name, lat_ms, auc, col, mk, offset in pts:
        ax_c.scatter([lat_ms], [auc], color=col, marker=mk, s=46, edgecolor="black", lw=0.6, zorder=4)
        ax_c.annotate(name, xy=(lat_ms, auc), xytext=offset, textcoords="offset points", fontsize=6.9, fontweight="bold", color=col)

    pts_sorted = sorted(pts, key=lambda t: t[1])
    pareto_x, pareto_y = [], []
    best_auc = -1.0
    for _, lx, ay, _, _, _ in pts_sorted:
        if ay > best_auc:
            pareto_x.append(lx)
            pareto_y.append(ay)
            best_auc = ay
    ax_c.plot(pareto_x, pareto_y, color=C_SLATE, ls="--", lw=1.0, zorder=2, label="Live Pareto frontier")
    ax_c.axvline(500.0, color=C_TERRA, ls=":", lw=1.0, label="500 ms target")

    ax_c.set_xscale("log")
    ax_c.set_xlim(0.6, 22000.0)
    ax_c.set_ylim(0.79, 0.945)
    ax_c.set_xlabel("Live ESP32-CAM Q15 Latency (ms, log scale)")
    ax_c.set_ylabel("KSDD2 3-Seed ROC-AUC")
    ax_c.set_title("(c) Live ESP32-CAM Latency vs. KSDD2 ROC-AUC Pareto")
    ax_c.legend(loc="lower right", fontsize=6.7, frameon=True, facecolor="white")

    fig.suptitle("Live Microcontroller Deployment Across 3 CPU ISAs: $\\mathbf{x}_{94}$ Peers vs. Embedded CNNs", y=0.99)
    fig.savefig(out_path)
    plt.close(fig)
    logger.info("Saved Fig 4 -> %s", out_path)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m experiments.generate_baseline_figures",
        description="Regenerate the 4 publication figures for baseline.",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=PROJECT_ROOT.parent / "baseline" / "figures",
        help="Output directory for generated PNG figures.",
    )
    return parser


def main(argv: list[str] | None = None, project_root: Path = PROJECT_ROOT) -> int:
    configure_logging()
    args = build_parser().parse_args(argv)
    _apply_rcparams()
    out_dir = args.out_dir.resolve()
    try:
        _plot_fig1_pyramid_framework(project_root, out_dir / "fig_meth_pyramid_framework.png")
        _plot_fig2_polarity_peers(project_root, out_dir / "fig_meth_polarity_peers.png")
        _plot_fig3_peers_vs_cnns(project_root, out_dir / "fig_peers_vs_cnns_benchmark.png")
        _plot_fig4_hw_cross_board(project_root, out_dir / "fig_hw_cross_board.png")
        return 0
    except (FileNotFoundError, KeyError, ValueError, OSError) as exc:
        logger.error("Figure generation failed: %s", exc)
        raise SystemExit(f"error: {exc}") from exc


if __name__ == "__main__":
    raise SystemExit(main())
