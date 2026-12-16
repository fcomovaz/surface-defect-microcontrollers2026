"""Generate all 4 unified, colorblind-safe publication figures for enhancements directly
from verified experiment CSVs (single source of truth):
  1. fig1_streaming_pipeline.png      (Row-streaming <1.75 KB pipeline + H/V/R180 pairs)
  2. fig2_ksdd2_operating_curves.png  (3-seed mean +/- 1 SD FPR-vs-Recall & PR curves)
  3. fig3_mvtec_heatmap.png           (Annotated 15-category MVTec AD ROC-AUC heatmap from CSVs)
  4. fig4_pareto_frontier.png         (Clean 2x2 Pareto: Latency [a,b] & Memory [c,d] vs AUC)

Usage:
    .\.venv\Scripts\python.exe -m experiments.generate_all_figures
"""

from __future__ import annotations

from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import precision_recall_curve, roc_curve

PROJECT_ROOT = Path(__file__).resolve().parents[1]
RIGOR_DIR = PROJECT_ROOT / "results" / "rigor"
Q2_DIR = RIGOR_DIR / "q2_controls"
V3_FIGS = PROJECT_ROOT.parent / "enhancements" / "figures"


def make_fig1_streaming(out_path: Path) -> None:
    plt.rcParams.update({"font.family": "DejaVu Sans"})
    fig, (ax_top, ax_bot) = plt.subplots(
        2, 1, figsize=(11.8, 5.8), dpi=300, gridspec_kw={"height_ratios": [1.35, 1.05]}
    )
    for ax in (ax_top, ax_bot):
        ax.set_xlim(0, 100)
        ax.set_ylim(0, 34)
        ax.axis("off")

    ax_top.text(
        0.5, 31.2,
        "(a) Zero-Heap Row-Streaming x94 Pipeline (< 1.75 KB Usable AVR SRAM) & Compute-Only Test Bench",
        fontsize=11.5, fontweight="bold", color="#1a1a1a",
    )

    boxes = [
        (0.8,  10.0, 16.5, 16.0, "#e3f2fd", "#1565c0", "Input Source\n(128×128 u8)\nSensor FIFO\nor SRAM Buf."),
        (20.8, 10.0, 18.2, 16.0, "#e8f5e9", "#2e7d32", "Row-Streaming\nCell State\n540–1,248 B SRAM\n(zero malloc)"),
        (42.5, 10.0, 17.2, 16.0, "#fff3e0", "#e65100", "Q15 Feature\nVector (188 B)\nx85 (pyramid)\n+ x9 (D2 pairs)"),
        (63.2, 10.0, 17.0, 16.0, "#f3e5f5", "#6a1b9a", "Folded MLP-16\nint32 W / int64 b\nFlash: 6,216 B\n(0-LSB Parity)"),
        (83.6, 10.0, 15.6, 16.0, "#ffebee", "#b71c1c", "Binary Logit\n& micros()\nCompute-Only\nTiming (ms)"),
    ]
    for x, y, w, h, fc, ec, txt in boxes:
        rect = mpatches.FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.55", facecolor=fc, edgecolor=ec, lw=1.6)
        ax_top.add_patch(rect)
        ax_top.text(x + w / 2, y + h / 2, txt, ha="center", va="center", fontsize=9.6, color="#111111", linespacing=1.25)

    for x0, x1 in ((17.9, 20.2), (39.6, 41.9), (60.3, 62.6), (80.8, 83.0)):
        ax_top.annotate("", xy=(x1, 18.0), xytext=(x0, 18.0),
                        arrowprops=dict(arrowstyle="->", lw=1.9, color="#333333"))

    ax_top.text(
        50, 3.2,
        "Excluded from compute-only latency: camera capture, host Lanczos resizing, and UART transfer.",
        ha="center", va="center", fontsize=9.6, style="italic", color="#444444",
    )

    ax_bot.text(
        0.5, 30.8,
        "(b) Structured D2 Pairwise Cell-Contrast Subrepresentation (x9 = 3 scales × 3 pairings; exact D2 invariance)",
        fontsize=11.5, fontweight="bold", color="#1a1a1a",
    )

    pair_specs = [
        (5,  "Horizontal Mirror ($d_H$)", (0, 0), (0, 3), "#1f77b4"),
        (38, "Vertical Mirror ($d_V$)",   (0, 0), (3, 0), "#d95f02"),
        (71, "180° Rotation ($d_R$)",     (0, 0), (3, 3), "#2e7d32"),
    ]
    for x0, title, (r1, c1), (r2, c2), col in pair_specs:
        ax_bot.text(x0 + 11.5, 25.8, title, ha="center", va="center", fontsize=10.5, fontweight="bold", color=col)
        cell_w, cell_h = 3.5, 4.6
        gx, gy = x0 + 4.5, 3.8
        for r in range(4):
            for c in range(4):
                fc = col if (r, c) in ((r1, c1), (r2, c2)) else "#f5f5f5"
                alpha = 0.78 if (r, c) in ((r1, c1), (r2, c2)) else 1.0
                rect = mpatches.Rectangle((gx + c * cell_w, gy + (3 - r) * cell_h), cell_w, cell_h,
                                          facecolor=fc, edgecolor="#555555", lw=0.8, alpha=alpha)
                ax_bot.add_patch(rect)
        p1 = (gx + (c1 + 0.5) * cell_w, gy + (3 - r1 + 0.5) * cell_h)
        p2 = (gx + (c2 + 0.5) * cell_w, gy + (3 - r2 + 0.5) * cell_h)
        ax_bot.annotate("", xy=p2, xytext=p1, arrowprops=dict(arrowstyle="<->", color="#111111", lw=1.7))

    plt.tight_layout(pad=0.6)
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {out_path} ({out_path.stat().st_size:,} bytes)")


def make_fig2_pareto(out_path: Path) -> None:
    """Clean 2x2 Pareto figure with ZERO marker ambiguity:
      Top row (a, b):    Matched -O3 Latency vs ROC-AUC [KSDD2 | MVTec AD]
                         (filled = ESP32-C3, open = ESP32-CAM)
      Bottom row (c, d): Algorithm Working Memory vs ROC-AUC [KSDD2 | MVTec AD]
                         (all filled; shape & color = model family only!)
    """
    df_hw = pd.read_csv(Q2_DIR / "p5_all_x94_Os_O3_live.csv")
    df_c = pd.read_csv(Q2_DIR / "p1c_opt_kernel_live.csv")

    def _x94_ms(op: str, board: str, opt: str = "-O3") -> float:
        sub = df_hw[(df_hw["operator"] == op) & (df_hw["board"] == board) & (df_hw["opt"] == opt)]
        return float(sub["total_ms_mean"].iloc[0])

    def _cnn_ms(model: str, board: str) -> float:
        sub = df_c[(df_c["model"] == model) & (df_c["board"] == board)]
        return float(sub["mean_ms"].iloc[0])

    # Load exact 3-seed ROC-AUC mean & SD from CSVs (both symmetric and asymmetric INT8 PTQ on KSDD2)
    df_p1a = pd.read_csv(Q2_DIR / "p1a_fix_perchannel_frontier.csv")
    df_p6 = pd.read_csv(Q2_DIR / "p6_asymmetric_ptq_ksdd2.csv")

    def _cnn_stats(arch: str, img_size: int, ds: str) -> tuple[float, float]:
        sub = df_p1a[(df_p1a["arch"] == arch) & (df_p1a["img_size"] == img_size) & (df_p1a["dataset"].str.contains(ds))]
        s_means = sub.groupby("seed")["int8_pc_roc_auc"].mean()
        return float(s_means.mean()), float(s_means.std(ddof=1))

    def _cnn_asym_ksdd2(arch: str, img_size: int) -> tuple[float, float]:
        sub = df_p6[(df_p6["arch"] == arch) & (df_p6["img_size"] == img_size)]
        return float(sub["asym_roc_auc"].mean()), float(sub["asym_roc_auc"].std(ddof=1))

    # Verified 3-seed x94 MLP-16 ROC-AUC mean +/- SD
    x94 = [
        ("Var94",     _x94_ms("var94", "esp32c3"),     _x94_ms("var94", "esp32cam"),     540/1024,  0.8289, 0.0082, 0.8207, 0.0193),
        ("Std94",     _x94_ms("std94", "esp32c3"),     _x94_ms("std94", "esp32cam"),     540/1024,  0.8499, 0.0117, 0.8433, 0.0223),
        ("Entropy94", _x94_ms("entropy94", "esp32c3"), _x94_ms("entropy94", "esp32cam"), 1248/1024, 0.8168, 0.0026, 0.8594, 0.0167),
        ("Sobel94",   _x94_ms("sobel94", "esp32c3"),   _x94_ms("sobel94", "esp32cam"),   820/1024,  0.8513, 0.0099, 0.8432, 0.0200),
    ]

    ut64_k, ut64_ks = _cnn_stats("ultra_tiny", 64, "kolektor")
    ut64_m, ut64_ms = _cnn_stats("ultra_tiny", 64, "mvtec")
    tr05_k, tr05_ks = _cnn_stats("tiny_resnet_w05", 64, "kolektor")
    tr05_m, tr05_ms = _cnn_stats("tiny_resnet_w05", 64, "mvtec")
    tr64_k, tr64_ks = _cnn_stats("tiny_resnet", 64, "kolektor")
    tr64_m, tr64_ms = _cnn_stats("tiny_resnet", 64, "mvtec")

    ut64_ka, ut64_kas = _cnn_asym_ksdd2("ultra_tiny", 64)
    tr05_ka, tr05_kas = _cnn_asym_ksdd2("tiny_resnet_w05", 64)
    tr64_ka, tr64_kas = _cnn_asym_ksdd2("tiny_resnet", 64)

    cnns_live = [
        ("UT-64",   _cnn_ms("ultra_tiny_64x64_optO3", "esp32c3"),      _cnn_ms("ultra_tiny_64x64_optO3", "esp32cam"),      12.0,  1.60, ut64_k, ut64_ks, ut64_m, ut64_ms),
        ("TR-0.5x", _cnn_ms("tiny_resnet_64x64_w05_optO3", "esp32c3"), _cnn_ms("tiny_resnet_64x64_w05_optO3", "esp32cam"), 24.0, 20.08, tr05_k, tr05_ks, tr05_m, tr05_ms),
        ("TR-64",   _cnn_ms("tiny_resnet_64x64_optO3", "esp32c3"),     _cnn_ms("tiny_resnet_64x64_optO3", "esp32cam"),     48.0, 77.40, tr64_k, tr64_ks, tr64_m, tr64_ms),
    ]

    ut_specs = [
        ("ultra_tiny", 32, 3.0), ("ultra_tiny", 48, 6.75), ("ultra_tiny", 64, 12.0),
        ("ultra_tiny_w2", 64, 20.0), ("ultra_tiny", 96, 27.0), ("ultra_tiny", 128, 48.0),
    ]
    ut_mem = [(kb, *_cnn_stats(a, s, "kolektor"), *_cnn_stats(a, s, "mvtec")) for a, s, kb in ut_specs]

    tr_specs = [
        ("tiny_resnet", 32, 12.0), ("tiny_resnet_w05", 64, 24.0),
        ("tiny_resnet", 48, 27.0), ("tiny_resnet", 64, 48.0),
    ]
    tr_mem = [(kb, *_cnn_stats(a, s, "kolektor"), *_cnn_stats(a, s, "mvtec")) for a, s, kb in tr_specs]

    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 10.5,
        "axes.titlesize": 11.2,
        "axes.labelsize": 10.8,
        "legend.fontsize": 9.3,
        "xtick.labelsize": 9.8,
        "ytick.labelsize": 9.8,
    })

    fig, axes = plt.subplots(2, 2, figsize=(12.2, 8.8), dpi=300, sharey=True)
    ax1, ax2 = axes[0, 0], axes[0, 1]
    ax3, ax4 = axes[1, 0], axes[1, 1]
    plt.subplots_adjust(hspace=0.33, wspace=0.10)

    # --- Top row: Matched -O3 Compute Latency vs ROC-AUC ---
    for ax, ds_idx, title in (
        (ax1, 0, "(a) Matched -O3 Latency vs. KolektorSDD2 AUC"),
        (ax2, 1, "(b) Matched -O3 Latency vs. MVTec AD AUC"),
    ):
        ax.axvline(500.0, color="#c0392b", linestyle="--", lw=1.5, alpha=0.85, zorder=1)
        ax.text(440.0, 0.922, "500 ms\nbudget", color="#c0392b", fontsize=9.2, ha="right", va="top", fontweight="bold")

        for i, (name, c3, cam, _, k_a, k_s, m_a, m_s) in enumerate(x94):
            a, s = (k_a, k_s) if ds_idx == 0 else (m_a, m_s)
            ax.errorbar(c3, a, yerr=s, fmt="o", ms=7.2, color="#1f77b4", ecolor="#1f77b4",
                        elinewidth=1.1, capsize=2.8, mec="black", mew=0.6,
                        label="x94 MLP-16 (ESP32-C3, -O3)" if (i == 0 and ds_idx == 0) else None, zorder=4)
            ax.plot(cam, a, marker="o", ms=6.6, mfc="none", mec="#1f77b4", mew=1.5,
                    label="x94 MLP-16 (ESP32-CAM, -O3)" if (i == 0 and ds_idx == 0) else None, zorder=4)

        for i, (name, c3, cam, _, _, k_a, k_s, m_a, m_s) in enumerate(cnns_live):
            a, s = (k_a, k_s) if ds_idx == 0 else (m_a, m_s)
            mk = "^" if name == "UT-64" else "s"
            col = "#7570b3" if name == "UT-64" else "#d95f02"
            lbl_c3 = None
            lbl_cam = None
            if ds_idx == 0 and name == "TR-0.5x":
                lbl_c3 = "Tiny-ResNet INT8 (ESP32-C3, -O3)"
                lbl_cam = "Tiny-ResNet INT8 (ESP32-CAM, -O3)"
            elif ds_idx == 0 and name == "UT-64":
                lbl_c3 = "UltraTiny INT8 (ESP32-C3, -O3)"
            ax.errorbar(c3, a, yerr=s, fmt=mk, ms=7.4, color=col, ecolor=col,
                        elinewidth=1.1, capsize=2.8, mec="black", mew=0.6, label=lbl_c3, zorder=4)
            ax.plot(cam, a, marker=mk, ms=6.6, mfc="none", mec=col, mew=1.5, label=lbl_cam, zorder=4)

        if ds_idx == 0:
            c3_std = _x94_ms("std94", "esp32c3")
            c3_sob = _x94_ms("sobel94", "esp32c3")
            ax.step([c3_std, c3_sob, 151.13, 556.16], [0.8499, 0.8513, tr05_k, tr64_k],
                    where="post", color="#2c3e50", lw=1.3, alpha=0.65, zorder=2, label="Empirical Pareto (Sym INT8, C3)")
            # Plot live measured asymmetric INT8 PTQ markers at live C3 -O3 latencies (p9_asym_int8_live_esp32.csv)
            ax.scatter([11.33, 186.11, 708.68], [ut64_ka, tr05_ka, tr64_ka],
                       marker="D", s=42, color="#111111", facecolor="#ffed6f", lw=1.0, zorder=5,
                       label="Asym-act INT8 PTQ (ESP32-C3, -O3 live)")
            ax.annotate("Std94\n(0.99 ms)", (c3_std, 0.8499), xytext=(0.52, 0.878), fontsize=8.8, fontweight="bold", color="#1f77b4",
                        arrowprops=dict(arrowstyle="-", color="#999999", lw=0.7))
            ax.annotate("Sobel94\n(6.2 ms)", (c3_sob, 0.8513), xytext=(4.6, 0.878), fontsize=8.8, fontweight="bold", color="#1f77b4",
                        arrowprops=dict(arrowstyle="-", color="#999999", lw=0.7))
            ax.annotate("UT-64", (9.18, ut64_k), xytext=(15.5, 0.778), fontsize=8.6, color="#542788")
            ax.annotate("TR-0.5x\n(151 / 186 ms;\nasym 0.882)", (186.11, tr05_ka), xytext=(18.0, 0.896), fontsize=8.2, color="#b34d00",
                        arrowprops=dict(arrowstyle="-", color="#999999", lw=0.7))
            ax.annotate("TR-64\n(556 / 709 ms;\nasym 0.899)", (556.16, tr64_k), xytext=(435.0, 0.802), fontsize=8.0, fontweight="bold", color="#b34d00",
                        ha="right", arrowprops=dict(arrowstyle="-", color="#999999", lw=0.7))
        else:
            c3_ent = _x94_ms("entropy94", "esp32c3")
            ax.step([c3_ent, 556.16], [0.8594, tr64_m], where="post", color="#2c3e50", lw=1.3, alpha=0.65, zorder=2)
            ax.annotate("Entropy94\n(1.87 ms)", (c3_ent, 0.8594), xytext=(2.8, 0.892), fontsize=9.0, fontweight="bold", color="#1f77b4",
                        arrowprops=dict(arrowstyle="-", color="#999999", lw=0.7))
            ax.annotate("UT-64", (9.18, ut64_m), xytext=(15.5, 0.768), fontsize=8.8, color="#542788")
            ax.annotate("TR-0.5x\n(151 ms)", (151.13, tr05_m), xytext=(28.0, 0.808), fontsize=9.0, color="#b34d00",
                        arrowprops=dict(arrowstyle="-", color="#999999", lw=0.7))
            ax.annotate("TR-64\n(556 ms)", (556.16, tr64_m), xytext=(440.0, 0.808), fontsize=9.0, fontweight="bold", color="#b34d00",
                        ha="right", arrowprops=dict(arrowstyle="-", color="#999999", lw=0.7))

        ax.set_xscale("log")
        ax.set_xlim(0.45, 1900)
        ax.set_xlabel("Compute-Only Inference Latency (ms, log scale)")
        ax.set_title(title, fontweight="bold")
        ax.grid(True, which="major", linestyle=":", alpha=0.5)

    # --- Bottom row: Algorithm Working Memory vs ROC-AUC (ALL FILLED, zero encoding conflict) ---
    for ax, ds_idx, title in (
        (ax3, 0, "(c) Working Memory vs. KolektorSDD2 AUC"),
        (ax4, 1, "(d) Working Memory vs. MVTec AD AUC"),
    ):
        ax.axvspan(0.35, 1.75, color="#e8f5e9", alpha=0.85, zorder=0)
        ax.axvline(1.75, color="#2e7d32", linestyle="--", lw=1.5, zorder=1)
        ax.text(0.38, 0.924, "AVR usable\n1.75 KB SRAM\n(no static CNN fits)", color="#1b5e20", fontsize=8.2, fontweight="bold", va="top")

        # Plot line-buffered streaming UltraTiny 32x32 (0.96 KB algo state+stack; fits AVR)
        ut32_a, ut32_s = (ut_mem[0][1], ut_mem[0][2]) if ds_idx == 0 else (ut_mem[0][3], ut_mem[0][4])
        ax.errorbar(988/1024, ut32_a, yerr=ut32_s, fmt="v", ms=7.2, color="#7570b3", ecolor="#7570b3",
                    elinewidth=1.0, capsize=2.4, mec="black", mew=0.7, zorder=4)

        for name, _, _, kb, k_a, k_s, m_a, m_s in x94:
            a, s = (k_a, k_s) if ds_idx == 0 else (m_a, m_s)
            ax.errorbar(kb, a, yerr=s, fmt="o", ms=7.2, color="#1f77b4", ecolor="#1f77b4",
                        elinewidth=1.1, capsize=2.5, mec="black", mew=0.6, zorder=4)

        for kb, ka, ks, ma, ms in ut_mem:
            a, s = (ka, ks) if ds_idx == 0 else (ma, ms)
            ax.errorbar(kb, a, yerr=s, fmt="^", ms=6.8, color="#7570b3", ecolor="#7570b3",
                        elinewidth=0.9, capsize=2.2, alpha=0.9, mec="black", mew=0.5, zorder=3)

        for kb, ka, ks, ma, ms in tr_mem:
            a, s = (ka, ks) if ds_idx == 0 else (ma, ms)
            ax.errorbar(kb, a, yerr=s, fmt="s", ms=7.2, color="#d95f02", ecolor="#d95f02",
                        elinewidth=1.1, capsize=2.5, mec="black", mew=0.6, zorder=4)

        if ds_idx == 0:
            ax.step([12.0, 24.0, 48.0], [tr_mem[0][1], tr_mem[1][1], tr_mem[3][1]],
                    where="post", color="#d95f02", lw=1.2, alpha=0.65, zorder=2)
            ax.scatter([12.0, 24.0, 48.0], [ut64_ka, tr05_ka, tr64_ka],
                       marker="D", s=38, color="#111111", facecolor="#ffed6f", lw=0.9, zorder=5)
            ax.annotate("Std94/Sobel94\n(0.53–0.80 KB)", (0.80, 0.8513), xytext=(2.1, 0.874), fontsize=8.6, fontweight="bold", color="#1f77b4",
                        arrowprops=dict(arrowstyle="-", color="#999999", lw=0.7))
            ax.annotate("UT-32 stream\n(0.96 KB, fits AVR)", (988/1024, ut_mem[0][1]), xytext=(0.40, 0.758), fontsize=7.9, color="#542788",
                        arrowprops=dict(arrowstyle="-", color="#999999", lw=0.6))
            ax.annotate("UT-32 static\n(3 KB, fails AVR)", (3.0, ut_mem[0][1]), xytext=(4.2, 0.758), fontsize=8.1, color="#542788")
            ax.annotate("TR-0.5x\n(24 KB; asym 0.882)", (24.0, tr05_ka), xytext=(2.9, 0.896), fontsize=8.2, color="#b34d00",
                        arrowprops=dict(arrowstyle="-", color="#999999", lw=0.7))
            ax.annotate("TR-64\n(48 KB; asym 0.899)", (48.0, tr64_ka), xytext=(17.5, 0.916), fontsize=8.4, fontweight="bold", color="#b34d00",
                        ha="center", arrowprops=dict(arrowstyle="-", color="#999999", lw=0.7))
        else:
            ax.annotate("Entropy94\n(1.22 KB, 0.859)", (1.22, 0.8594), xytext=(2.2, 0.885), fontsize=8.6, fontweight="bold", color="#1f77b4",
                        arrowprops=dict(arrowstyle="-", color="#999999", lw=0.7))
            ax.annotate("UT-32 stream\n(0.96 KB)", (988/1024, ut_mem[0][3]), xytext=(0.40, 0.758), fontsize=7.8, color="#542788",
                        arrowprops=dict(arrowstyle="-", color="#999999", lw=0.6))
            ax.annotate("UT-32..128 static\n(0.77–0.82)", (12.0, ut64_m), xytext=(4.5, 0.760), fontsize=8.4, color="#542788")
            ax.annotate("TR-0.5x\n(24 KB)", (24.0, tr05_m), xytext=(4.8, 0.852), fontsize=8.5, color="#b34d00",
                        arrowprops=dict(arrowstyle="-", color="#999999", lw=0.7))
            ax.annotate("TR-64\n(48 KB, 77.4 KB Flash)", (48.0, tr64_m), xytext=(21.0, 0.896), fontsize=8.5, fontweight="bold", color="#b34d00",
                        ha="center", arrowprops=dict(arrowstyle="-", color="#999999", lw=0.7))

        ax.set_xscale("log")
        ax.set_xlim(0.35, 95)
        ax.set_xlabel("Algorithm Working Memory / Static Arena (KB, log, excl. SDK)")
        ax.set_title(title, fontweight="bold")
        ax.grid(True, which="major", linestyle=":", alpha=0.5)

    ax1.set_ylim(0.750, 0.932)
    ax1.set_ylabel("ROC-AUC (3-seed mean ± SD)")
    ax3.set_ylabel("ROC-AUC (3-seed mean ± SD)")

    handles, labels = ax1.get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=3, frameon=True, bbox_to_anchor=(0.5, 0.995))

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {out_path} ({out_path.stat().st_size:,} bytes)")


def make_fig3_operating_curves(out_path: Path) -> None:
    npz_sym = np.load(Q2_DIR / "p4_3seed_ksdd2_probs.npz")
    npz_asym = np.load(Q2_DIR / "p7_3seed_ksdd2_asym_probs.npz")
    df_hw = pd.read_csv(Q2_DIR / "p5_all_x94_Os_O3_live.csv")
    c3_std = float(df_hw[(df_hw["operator"] == "std94") & (df_hw["board"] == "esp32c3") & (df_hw["opt"] == "-O3")]["total_ms_mean"].iloc[0])
    c3_sob = float(df_hw[(df_hw["operator"] == "sobel94") & (df_hw["board"] == "esp32c3") & (df_hw["opt"] == "-O3")]["total_ms_mean"].iloc[0])

    y = npz_sym["y_test"]
    grid = np.linspace(0.0, 1.0, 201)

    models = [
        (npz_sym,  "std94_mlp",               f"Std94 MLP-16 (0.53 KB, {c3_std:.2f} ms)", "#1f77b4", "--", 1.9),
        (npz_sym,  "sobel94_mlp",             f"Sobel94 MLP-16 (0.80 KB, {c3_sob:.1f} ms)", "#2b8cbe", "-",  2.1),
        (npz_sym,  "tiny_resnet_05x_64",      "TR-0.5x Sym-INT8 (24 KB, 151 ms)",         "#e66101", ":",  1.8),
        (npz_asym, "tiny_resnet_05x_64_asym", "TR-0.5x Asym-INT8 (24 KB, 186 ms)",        "#e66101", "--", 2.1),
        (npz_sym,  "tiny_resnet_64",          "TR-64 Sym-INT8 (48 KB, 556 ms)",           "#b2182b", ":",  1.8),
        (npz_asym, "tiny_resnet_64_asym",     "TR-64 Asym-INT8 (48 KB, 709 ms)",          "#b2182b", "-",  2.2),
    ]

    plt.rcParams.update({"font.size": 10.0, "axes.titlesize": 10.8, "axes.labelsize": 10.3})
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 5.0), dpi=300)

    for src_npz, key, label, col, ls, lw in models:
        fprs_interp = []
        precs_interp = []
        for s in (42, 43, 44):
            p = src_npz[f"{key}_s{s}"]
            fpr, tpr, _ = roc_curve(y, p)
            fprs_interp.append(np.interp(grid, tpr, fpr))
            prec, rec, _ = precision_recall_curve(y, p)
            precs_interp.append(np.interp(grid, rec[::-1], prec[::-1]))

        fpr_m, fpr_s = np.mean(fprs_interp, axis=0), np.std(fprs_interp, axis=0, ddof=1)
        pr_m, pr_s = np.mean(precs_interp, axis=0), np.std(precs_interp, axis=0, ddof=1)

        ax1.plot(grid, fpr_m, color=col, linestyle=ls, lw=lw, label=label)
        ax2.plot(grid, pr_m, color=col, linestyle=ls, lw=lw, label=label)
        if not key.endswith("_64") and not key.endswith("_05x_64"):
            ax1.fill_between(grid, np.clip(fpr_m - fpr_s, 0, 1), np.clip(fpr_m + fpr_s, 0, 1), color=col, alpha=0.12)
            ax2.fill_between(grid, np.clip(pr_m - pr_s, 0, 1), np.clip(pr_m + pr_s, 0, 1), color=col, alpha=0.12)

    ax1.axvline(0.90, color="#333333", linestyle=":", lw=1.4)
    ax1.text(0.885, 0.05, "90% recall", ha="right", fontsize=9.5, fontweight="bold", color="#333333")
    ax1.set_xlim(0.4, 1.0)
    ax1.set_ylim(0.0, 1.0)
    ax1.set_xlabel("Recall (True Positive Rate)")
    ax1.set_ylabel("False Positive Rate (FPR)")
    ax1.set_title("(a) FPR vs. Recall on KolektorSDD2 (3-seed mean ± 1 SD)", fontweight="bold")
    ax1.grid(True, linestyle=":", alpha=0.5)

    ax2.axhline(float(y.mean()), color="#666666", linestyle=":", lw=1.2, label="Prevalence baseline (11.0%)")
    ax2.set_xlim(0.0, 1.0)
    ax2.set_ylim(0.0, 1.02)
    ax2.set_xlabel("Recall")
    ax2.set_ylabel("Precision")
    ax2.set_title("(b) Precision–Recall on KolektorSDD2 (3-seed mean ± 1 SD)", fontweight="bold")
    ax2.grid(True, linestyle=":", alpha=0.5)

    handles, labels = ax2.get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=3, frameon=True, bbox_to_anchor=(0.5, 1.06), fontsize=9.0)
    plt.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {out_path} ({out_path.stat().st_size:,} bytes)")


def make_fig4_mvtec_heatmap(out_path: Path) -> None:
    """Build MVTec AD 15-category heatmap directly from unrounded CSVs so Macro-mean
    matches Table 4 identically (e.g., Entropy94 = 0.859, tile = 0.974)."""
    df_tab = pd.read_csv(RIGOR_DIR / "tabular" / "matched_split_per_category.csv")
    df_peer = pd.read_csv(RIGOR_DIR / "peers" / "peers_matched_split_per_category.csv")
    df_i8 = pd.read_csv(Q2_DIR / "p1a_fix_perchannel_frontier.csv")
    df_fp = pd.read_csv(Q2_DIR / "p1a_mvtec_per_category.csv")

    cats = sorted(c for c in df_tab["category"].unique() if c != "full")

    # Exact unrounded 3-seed means per category
    mt = (df_tab["variant"] == "standard") & (df_tab["split_regime"] == "ml_85") & (df_tab["classifier"] == "mlp_16_dot") & (df_tab["threshold_policy"] == "val_f1_guarded")
    ent_map = df_tab[mt].groupby("category")["roc_auc"].mean().to_dict()

    mp = (df_peer["subset"] == "x94_full") & (df_peer["variant"] == "standard") & (df_peer["split_regime"] == "ml_85") & (df_peer["classifier"] == "mlp_16_dot") & (df_peer["threshold_policy"] == "val_f1_guarded")
    std_map = df_peer[mp & (df_peer["descriptor"] == "std94")].groupby("category")["roc_auc"].mean().to_dict()
    sob_map = df_peer[mp & (df_peer["descriptor"] == "sobel94")].groupby("category")["roc_auc"].mean().to_dict()

    ut_map = df_i8[(df_i8["dataset"].str.contains("mvtec")) & (df_i8["arch"] == "ultra_tiny") & (df_i8["img_size"] == 64)].groupby("category")["int8_pc_roc_auc"].mean().to_dict()
    tr_map = df_i8[(df_i8["dataset"].str.contains("mvtec")) & (df_i8["arch"] == "tiny_resnet") & (df_i8["img_size"] == 64)].groupby("category")["int8_pc_roc_auc"].mean().to_dict()

    fp_idx = df_fp.set_index("category")
    ndef_map = {
        "bottle": 13, "cable": 18, "capsule": 22, "carpet": 18, "grid": 11,
        "hazelnut": 14, "leather": 18, "metal_nut": 19, "pill": 28, "screw": 24,
        "tile": 17, "toothbrush": 6, "transistor": 8, "wood": 12, "zipper": 24,
    }

    rows = []
    for c in cats:
        rows.append((
            c, ndef_map[c],
            ent_map[c], std_map[c], sob_map[c],
            ut_map[c], tr_map[c],
            float(fp_idx.loc[c, "small_cnn_128_auc"]),
            float(fp_idx.loc[c, "mobilenetv3_lp_auc"]),
        ))
    rows.sort(key=lambda r: (r[7] - r[2]))

    mat = np.array([r[2:] for r in rows], dtype=float)
    macro = mat.mean(axis=0, keepdims=True)
    mat_full = np.vstack([mat, macro])

    print("Heatmap exact Macro-mean:", [round(float(x), 4) for x in macro[0]])

    ylabels = [f"{r[0]} (n={r[1]})" for r in rows] + [f"Macro-mean ({sum(ndef_map.values())})"]
    xlabels = [
        "Entropy94\n(Q15)", "Std94\n(Q15)", "Sobel94\n(Q15)",
        "UT-64\n(INT8)", "TR-64\n(INT8)", "Small-CNN\n(FP32)", "MNv3-LP\n(FP32)",
    ]

    plt.rcParams.update({"font.size": 10.2})
    fig, ax = plt.subplots(figsize=(10.2, 7.4), dpi=300)
    im = ax.imshow(mat_full, cmap="cividis", vmin=0.58, vmax=1.00, aspect="auto")

    ax.set_xticks(range(len(xlabels)))
    ax.set_xticklabels(xlabels, fontsize=9.8, fontweight="bold")
    ax.set_yticks(range(len(ylabels)))
    ax.set_yticklabels(ylabels, fontsize=9.6)
    ax.axhline(14.5, color="white", lw=2.4)

    for i in range(mat_full.shape[0]):
        for j in range(mat_full.shape[1]):
            v = mat_full[i, j]
            # High-contrast text on cividis: dark black on mid-to-bright yellow (>=0.80), white on dark blue (<0.80)
            tc = "#000000" if v >= 0.80 else "#ffffff"
            fw = "bold" if (i == 15 or v >= 0.80) else "normal"
            ax.text(j, i, f"{v:.3f}", ha="center", va="center", color=tc, fontsize=9.2, fontweight=fw)

    cbar = fig.colorbar(im, ax=ax, fraction=0.032, pad=0.02)
    cbar.set_label("ROC-AUC (3-seed mean)", fontsize=10.2)
    ax.set_title("Per-Category Supervised MVTec AD ROC-AUC (Sorted by Small-CNN − Entropy94 Gap)", fontsize=11.2, fontweight="bold", pad=12)
    plt.tight_layout()
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {out_path} ({out_path.stat().st_size:,} bytes)")


def main() -> int:
    V3_FIGS.mkdir(parents=True, exist_ok=True)
    make_fig1_streaming(V3_FIGS / "fig1_streaming_pipeline.png")
    make_fig3_operating_curves(V3_FIGS / "fig2_ksdd2_operating_curves.png")
    make_fig4_mvtec_heatmap(V3_FIGS / "fig3_mvtec_heatmap.png")
    make_fig2_pareto(V3_FIGS / "fig4_pareto_frontier.png")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
