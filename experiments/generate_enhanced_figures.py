"""Generate readable 2-row publication-grade central Pareto figure for enhancements.

Layout:
  Top row:    (a) Latency vs. KolektorSDD2 AUC | (b) Latency vs. MVTec AD AUC
  Bottom row: (c) Algorithm Working Memory (Excl. SDK Harness) vs. AUC (both datasets)

All numbers verified directly from CSVs (including exact Entropy94 ESP32-CAM = 3.37 ms
and exact 3-seed SDs from matched_split_per_category.csv & peers_matched_split_per_category.csv).
"""

from __future__ import annotations

from pathlib import Path
import shutil

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

PROJECT_ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = PROJECT_ROOT.parent
V2_FIGS = REPO_ROOT / "baseline" / "figures"
V3_FIGS = REPO_ROOT / "enhancements" / "figures"


def make_fig2_pareto(out_path: Path) -> None:
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 10.0,
        "axes.titlesize": 11.0,
        "axes.labelsize": 10.5,
        "legend.fontsize": 9.0,
        "xtick.labelsize": 9.5,
        "ytick.labelsize": 9.5,
    })

    fig = plt.figure(figsize=(11.6, 8.2), dpi=300)
    gs = fig.add_gridspec(2, 2, height_ratios=[1.0, 1.0], hspace=0.34, wspace=0.14)
    ax1 = fig.add_subplot(gs[0, 0])
    ax2 = fig.add_subplot(gs[0, 1], sharey=ax1)
    ax3 = fig.add_subplot(gs[1, :])

    # Exact verified 3-seed mean +/- SD (MLP-16) and exact live latencies
    # (name, c3_ms, cam_ms, work_kb, k_auc, k_sd, m_auc, m_sd)
    x94 = [
        ("Var94",     1.60, 1.03, 540/1024,  0.8289, 0.0082, 0.8207, 0.0193),
        ("Std94",     1.83, 1.20, 540/1024,  0.8499, 0.0117, 0.8433, 0.0223),
        ("Entropy94", 2.40, 3.37, 1248/1024, 0.8168, 0.0026, 0.8594, 0.0167),
        ("Sobel94",   6.57, 3.71, 820/1024,  0.8513, 0.0099, 0.8432, 0.0200),
    ]

    # Measured -O3 unrolled INT8 CNNs (exact 0-LSB verified on C3 & CAM)
    cnns_live = [
        ("UT-64",    9.18,   12.14, 12.0,  1.6, 0.8008, 0.0226, 0.7852, 0.0130),
        ("TR-0.5x", 151.13, 188.92, 24.0, 20.6, 0.8676, 0.0183, 0.8431, 0.0149),
        ("TR-64",   556.16, 704.71, 48.0, 79.3, 0.8898, 0.0311, 0.8609, 0.0041),
    ]

    ut_mem = [
        (3.0,  0.7826), (6.75, 0.8033), (12.0, 0.8008),
        (20.0, 0.8377), (27.0, 0.8298), (48.0, 0.8478),
    ]
    tr_mem = [
        (12.0, 0.8073, 0.0231, 0.8359),
        (24.0, 0.8676, 0.0183, 0.8431),
        (27.0, 0.8378, 0.0114, 0.8486),
        (48.0, 0.8898, 0.0311, 0.8609),
    ]

    for ax, ds_idx, title in (
        (ax1, 0, "(a) Compute Latency vs. KolektorSDD2 ROC-AUC"),
        (ax2, 1, "(b) Compute Latency vs. MVTec AD ROC-AUC"),
    ):
        ax.axvline(500.0, color="#c0392b", linestyle="--", lw=1.4, alpha=0.85, zorder=1)
        ax.text(440.0, 0.918, "500 ms\nbudget", color="#c0392b", fontsize=8.8, ha="right", va="top", fontweight="bold")

        for i, (name, c3, cam, _, k_a, k_s, m_a, m_s) in enumerate(x94):
            a, s = (k_a, k_s) if ds_idx == 0 else (m_a, m_s)
            ax.errorbar(c3, a, yerr=s, fmt="o", ms=7.0, color="#1f77b4", ecolor="#1f77b4",
                        elinewidth=1.0, capsize=2.8, mec="black", mew=0.6,
                        label="x94 MLP-16 (ESP32-C3, -Os)" if (i == 0 and ds_idx == 0) else None, zorder=4)
            ax.plot(cam, a, marker="o", ms=6.2, mfc="none", mec="#1f77b4", mew=1.4,
                    label="x94 MLP-16 (ESP32-CAM, -Os)" if (i == 0 and ds_idx == 0) else None, zorder=4)

        for i, (name, c3, cam, _, _, k_a, k_s, m_a, m_s) in enumerate(cnns_live):
            a, s = (k_a, k_s) if ds_idx == 0 else (m_a, m_s)
            ax.errorbar(c3, a, yerr=s, fmt="s", ms=7.2, color="#d95f02", ecolor="#d95f02",
                        elinewidth=1.0, capsize=2.8, mec="black", mew=0.6,
                        label="INT8 CNN (ESP32-C3, -O3)" if (i == 0 and ds_idx == 0) else None, zorder=4)
            ax.plot(cam, a, marker="s", ms=6.4, mfc="none", mec="#d95f02", mew=1.4,
                    label="INT8 CNN (ESP32-CAM, -O3)" if (i == 0 and ds_idx == 0) else None, zorder=4)

        if ds_idx == 0:
            ax.step([1.83, 6.57, 151.13, 556.16], [0.8499, 0.8513, 0.8676, 0.8898],
                    where="post", color="#2c3e50", lw=1.2, alpha=0.6, zorder=2, label="Empirical Pareto (C3)")
            ax.annotate("Std94", (1.83, 0.8499), xytext=(1.05, 0.870), fontsize=8.8, fontweight="bold", color="#1f77b4")
            ax.annotate("Sobel94", (6.57, 0.8513), xytext=(6.2, 0.870), fontsize=8.8, fontweight="bold", color="#1f77b4")
            ax.annotate("UT-64", (9.18, 0.8008), xytext=(14.0, 0.780), fontsize=8.5, color="#b34d00")
            ax.annotate("TR-0.5x (151 ms)", (151.13, 0.8676), xytext=(22.0, 0.886), fontsize=8.5, color="#b34d00",
                        arrowprops=dict(arrowstyle="-", color="#999999", lw=0.7))
            ax.annotate("TR-64\n(556 ms)", (556.16, 0.8898), xytext=(590.0, 0.835), fontsize=8.5, fontweight="bold", color="#b34d00",
                        arrowprops=dict(arrowstyle="-", color="#999999", lw=0.7))
        else:
            ax.step([2.40, 556.16], [0.8594, 0.8609], where="post", color="#2c3e50", lw=1.2, alpha=0.6, zorder=2)
            ax.annotate("Entropy94 (2.4 ms)", (2.40, 0.8594), xytext=(2.8, 0.892), fontsize=8.8, fontweight="bold", color="#1f77b4",
                        arrowprops=dict(arrowstyle="-", color="#999999", lw=0.7))
            ax.annotate("UT-64", (9.18, 0.7852), xytext=(14.0, 0.770), fontsize=8.5, color="#b34d00")
            ax.annotate("TR-0.5x (151 ms)", (151.13, 0.8431), xytext=(26.0, 0.815), fontsize=8.5, color="#b34d00",
                        arrowprops=dict(arrowstyle="-", color="#999999", lw=0.7))
            ax.annotate("TR-64\n(556 ms)", (556.16, 0.8609), xytext=(590.0, 0.818), fontsize=8.5, fontweight="bold", color="#b34d00",
                        arrowprops=dict(arrowstyle="-", color="#999999", lw=0.7))

        ax.set_xscale("log")
        ax.set_xlim(0.7, 1400)
        ax.set_xlabel("Compute-Only Inference Latency (ms, log scale)")
        ax.set_title(title)
        ax.grid(True, which="major", linestyle=":", alpha=0.5)

    ax1.set_ylim(0.755, 0.928)
    ax1.set_ylabel("ROC-AUC (3-seed mean ± SD)")
    plt.setp(ax2.get_yticklabels(), visible=False)

    # Panel (c): full-width bottom panel — ultra readable!
    ax3.axvspan(0.35, 1.75, color="#e8f5e9", alpha=0.85, zorder=0)
    ax3.axvline(1.75, color="#2e7d32", linestyle="--", lw=1.4, zorder=1)
    ax3.text(0.39, 0.916, "ATmega328P usable SRAM (1.75 KB) — x94 exclusive", color="#1b5e20", fontsize=9.0, fontweight="bold", va="top")

    for name, _, _, kb, k_a, k_s, m_a, m_s in x94:
        ax3.errorbar(kb, k_a, yerr=k_s, fmt="o", ms=7.0, color="#1f77b4", ecolor="#1f77b4",
                     elinewidth=1.0, capsize=2.5, mec="black", mew=0.6, zorder=4)
        ax3.plot(kb, m_a, marker="o", ms=6.2, mfc="none", mec="#1f77b4", mew=1.4, zorder=4)

    for kb, k_a in ut_mem:
        ax3.plot(kb, k_a, marker="^", ms=6.8, color="#9467bd", alpha=0.88, zorder=3)

    for kb, k_a, k_s, m_a in tr_mem:
        ax3.errorbar(kb, k_a, yerr=k_s, fmt="s", ms=7.2, color="#d95f02", ecolor="#d95f02",
                     elinewidth=1.0, capsize=2.5, mec="black", mew=0.6, zorder=4)
        ax3.plot(kb, m_a, marker="s", ms=6.2, mfc="none", mec="#d95f02", mew=1.4, zorder=4)

    ax3.step([12.0, 24.0, 48.0], [0.8073, 0.8676, 0.8898], where="post", color="#d95f02", lw=1.2, alpha=0.65, zorder=2)

    ax3.annotate("Std94 / Var94 (0.53 KB)", (0.53, 0.8499), xytext=(0.40, 0.876), fontsize=8.6, color="#1f77b4")
    ax3.annotate("Sobel94 (0.80 KB)", (0.80, 0.8513), xytext=(0.82, 0.889), fontsize=8.6, color="#1f77b4")
    ax3.annotate("Entropy94 (1.22 KB, MVTec 0.859)", (1.22, 0.8594), xytext=(2.05, 0.872), fontsize=8.6, color="#1f77b4",
                 arrowprops=dict(arrowstyle="-", color="#999999", lw=0.7))
    ax3.annotate("UltraTiny 32 (3.0 KB, fails AVR)", (3.0, 0.7826), xytext=(3.6, 0.774), fontsize=8.5, color="#6a3d9a")
    ax3.annotate("Tiny-ResNet-0.5x 64 (24 KB arena, 21 KB Flash)", (24.0, 0.8676), xytext=(5.0, 0.896), fontsize=8.6, color="#b34d00",
                 arrowprops=dict(arrowstyle="-", color="#999999", lw=0.7))
    ax3.annotate("Tiny-ResNet 64 (48 KB arena, 79 KB Flash)", (48.0, 0.8898), xytext=(14.0, 0.913), fontsize=8.8, fontweight="bold", color="#b34d00",
                 arrowprops=dict(arrowstyle="-", color="#999999", lw=0.7))

    ax3.set_xscale("log")
    ax3.set_xlim(0.35, 75)
    ax3.set_ylim(0.755, 0.928)
    ax3.set_xlabel("Algorithm Working Memory / Static Activation Arena (KB, log scale, excluding SDK harness)")
    ax3.set_ylabel("ROC-AUC (3-seed mean ± SD)")
    ax3.set_title("(c) Algorithm Working Memory Regimes Across KolektorSDD2 (filled) and MVTec AD (open)")
    ax3.grid(True, which="major", linestyle=":", alpha=0.5)

    handles, labels = ax1.get_legend_handles_labels()
    h_ut = plt.Line2D([0], [0], marker="^", color="w", markerfacecolor="#9467bd", markersize=7.5, label="UltraTiny INT8 (Panel c)")
    h_op = plt.Line2D([0], [0], marker="o", color="w", mfc="none", mec="#333333", mew=1.4, markersize=6.5, label="Open: CAM (a,b) / MVTec (c)")
    handles.extend([h_ut, h_op])
    labels.extend(["UltraTiny INT8 (Panel c)", "Open: CAM (a,b) / MVTec (c)"])
    fig.legend(handles, labels, loc="upper center", ncol=4, frameon=True, bbox_to_anchor=(0.5, 0.995))

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {out_path} ({out_path.stat().st_size:,} bytes)")


def main() -> int:
    V3_FIGS.mkdir(parents=True, exist_ok=True)
    shutil.copy2(V2_FIGS / "fig_meth_pyramid_framework.png", V3_FIGS / "fig1_architecture_ablation.png")
    make_fig2_pareto(V3_FIGS / "fig2_pareto_frontier.png")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
