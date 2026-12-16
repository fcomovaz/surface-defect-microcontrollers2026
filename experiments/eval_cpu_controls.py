"""Q2 rigor CPU controls: D2 vs random |.| ablation, trivial/classical baselines,
bootstrap CIs, operating points (FPR@90/95% recall), and gain/contrast shift checks.

Uses exact split parity with `src.models.handcrafted_peers_eval` and `rigor_tabular`.

Usage (PowerShell from repository `code/` directory):
    .\\.venv\\Scripts\\python.exe -m experiments.eval_cpu_controls
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
import os
from pathlib import Path
import sys
import time
from typing import Any, Mapping, Sequence

if __name__ == "__main__":
    os.environ["CUDA_VISIBLE_DEVICES"] = ""

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
import pandas as pd
from PIL import Image
from skimage.feature import hog, local_binary_pattern
from sklearn.metrics import average_precision_score, f1_score, roc_auc_score, roc_curve

from configs.logging import configure_logging, logger
from src.features.asymmetry_maps import compute_asymmetry_features
from src.features.entropy_maps import compute_entropy_features
from src.features.handcrafted_peers import compute_peer_descriptor_f64
from src.models.handcrafted_peers_eval import (
    HandcraftedPeersConfig,
    _evaluate_binary_predictions,
    _load_paired_configs,
    build_partition_from_features,
    load_handcrafted_peers_config,
    load_metadata_and_images,
)
from src.models.rigor_tabular import (
    _score_one_class,
    build_seeded_classifier,
    select_decision_threshold,
)


def _write_csv(path: Path, rows: Sequence[Mapping[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        return
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


def _split_x85_by_scale(x85: np.ndarray, grid_levels: Sequence[int] = (1, 2, 4, 8)) -> dict[int, np.ndarray]:
    offset = 0
    out: dict[int, np.ndarray] = {}
    for g in grid_levels:
        n_cells = int(g) * int(g)
        out[int(g)] = x85[:, offset : offset + n_cells]
        offset += n_cells
    return out


def _compute_entropy94(images: np.ndarray, cfg: HandcraftedPeersConfig) -> np.ndarray:
    x85 = compute_entropy_features(images, grid_levels=cfg.descriptor.grid_levels, bins=16).astype(np.float64)
    by_scale = _split_x85_by_scale(x85, cfg.descriptor.grid_levels)
    x9 = compute_asymmetry_features(
        by_scale,
        scales=cfg.descriptor.asymmetry_scales,
        kinds=cfg.descriptor.asymmetry_kinds,
    ).astype(np.float64)
    return np.concatenate([x85, x9], axis=1)


def _compute_mean94(images: np.ndarray, cfg: HandcraftedPeersConfig) -> np.ndarray:
    """Trivial baseline: 85-cell pyramid of normalized mean intensity [0, 1] + 9 D2 residuals."""
    n = int(images.shape[0])
    size = int(images.shape[1])
    by_scale: dict[int, np.ndarray] = {}
    parts: list[np.ndarray] = []
    for g in cfg.descriptor.grid_levels:
        side = size // int(g)
        blocks = images.reshape(n, int(g), side, int(g), side)
        means = blocks.mean(axis=(2, 4), dtype=np.float64) / float(cfg.descriptor.max_intensity)
        flat = means.reshape(n, int(g) * int(g))
        by_scale[int(g)] = flat
        parts.append(flat)
    x85 = np.concatenate(parts, axis=1)
    x9 = compute_asymmetry_features(
        by_scale,
        scales=cfg.descriptor.asymmetry_scales,
        kinds=cfg.descriptor.asymmetry_kinds,
    ).astype(np.float64)
    return np.concatenate([x85, x9], axis=1)


def _compute_raw16x16(images: np.ndarray) -> np.ndarray:
    """Trivial baseline: 16x16 area-averaged raw pixels (256 features) in [0, 1]."""
    n = int(images.shape[0])
    # 128 / 16 = 8x8 exact block average (area downsampling)
    return (images.reshape(n, 16, 8, 16, 8).mean(axis=(2, 4), dtype=np.float64) / 255.0).reshape(n, 256)


def _compute_lbp_grid(images: np.ndarray) -> np.ndarray:
    """Classical baseline: uniform rotation-invariant LBP (P=8, R=1) on 4x4 spatial grid (160 features)."""
    def _one(im: np.ndarray) -> np.ndarray:
        lbp = local_binary_pattern(im, P=8, R=1, method="ror" if False else "uniform")
        # uniform LBP with P=8 has 10 bins: 0..9
        feats: list[np.ndarray] = []
        cell = im.shape[0] // 4
        for r in range(4):
            for c in range(4):
                patch = lbp[r * cell : (r + 1) * cell, c * cell : (c + 1) * cell]
                hist, _ = np.histogram(patch, bins=np.arange(11), density=True)
                feats.append(hist)
        return np.concatenate(feats).astype(np.float64)

    with ThreadPoolExecutor(max_workers=8) as pool:
        rows = list(pool.map(_one, images))
    return np.stack(rows, axis=0)


def _compute_hog_128(images: np.ndarray) -> np.ndarray:
    """Classical baseline: HOG (8 orientations, 16x16 cell, 2x2 block -> 1568 features)."""
    def _one(im: np.ndarray) -> np.ndarray:
        return hog(
            im,
            orientations=8,
            pixels_per_cell=(16, 16),
            cells_per_block=(2, 2),
            block_norm="L2-Hys",
            feature_vector=True,
        ).astype(np.float64)

    with ThreadPoolExecutor(max_workers=8) as pool:
        rows = list(pool.map(_one, images))
    return np.stack(rows, axis=0)


def _compute_random_abs_features(
    x85: np.ndarray,
    grid_levels: Sequence[int],
    asym_scales: Sequence[int],
    rng: np.random.Generator,
) -> np.ndarray:
    """Compute 9 non-symmetry |.| features using 3 random fixed-point-free cell permutations per scale."""
    by_scale = _split_x85_by_scale(x85, grid_levels)
    cols: list[np.ndarray] = []
    for g in asym_scales:
        mat = by_scale[int(g)]  # [N, g*g]
        m = int(g) * int(g)
        for _ in range(3):
            # Random derangement / non-identity permutation
            perm = rng.permutation(m)
            while np.any(perm == np.arange(m)):
                perm = rng.permutation(m)
            diff = np.mean(np.abs(mat - mat[:, perm]), axis=1)
            cols.append(diff)
    return np.stack(cols, axis=1)


def _extract_operator(images: np.ndarray, op_name: str, cfg: HandcraftedPeersConfig) -> np.ndarray:
    if op_name == "entropy94":
        return _compute_entropy94(images, cfg)
    return compute_peer_descriptor_f64(
        images,
        peer_name=op_name,
        grid_levels=cfg.descriptor.grid_levels,
        asym_scales=cfg.descriptor.asymmetry_scales,
        asym_kinds=cfg.descriptor.asymmetry_kinds,
        max_intensity=cfg.descriptor.max_intensity,
    )


def _fpr_at_recall(y_true: np.ndarray, y_score: np.ndarray, target_recall: float) -> float:
    fpr, tpr, _ = roc_curve(y_true, y_score)
    idx = np.where(tpr >= target_recall)[0]
    if len(idx) == 0:
        return 1.0
    return float(fpr[idx[0]])


def _eval_split(
    x_all: np.ndarray,
    df: pd.DataFrame,
    cls_cfg: Any,
    cnn_cfg: Any,
    cfg: HandcraftedPeersConfig,
    seed: int,
    clf_name: str,
    object_name: str | None = None,
) -> tuple[dict[str, Any], np.ndarray, np.ndarray, float]:
    """Fit classifier on matched split and return metrics + (y_test, test_probs, th_guarded)."""
    part = build_partition_from_features(
        df_meta=df,
        X_all_features=x_all,
        cls_cfg=cls_cfg,
        cnn_cfg=cnn_cfg,
        object_name=object_name,
        seed=seed,
        val_size_override=cfg.matched_split.val_size,
    )
    model = build_seeded_classifier(clf_name, cls_cfg, seed, dt_pass_seed=cfg.matched_split.dt_pass_seed)
    model.fit(part.X_train, part.y_train)
    test_probs = np.asarray(model.predict_proba(part.X_test)[:, 1], dtype=np.float64)

    _, _, _, _, f1_fixed, roc_auc, pr_auc, _, col_fixed = _evaluate_binary_predictions(
        part.y_test, test_probs, 0.50
    )
    val_probs = np.asarray(model.predict_proba(part.X_val)[:, 1], dtype=np.float64)
    sel_g = select_decision_threshold(
        part.y_val,
        val_probs,
        "val_f1_guarded",
        cfg.thresholds,
    )
    th_g = float(sel_g.threshold)
    _, _, _, _, f1_grd, _, _, _, col_grd = _evaluate_binary_predictions(
        part.y_test, test_probs, th_g
    )

    out = {
        "roc_auc": float(roc_auc),
        "pr_auc": float(pr_auc),
        "f1_fixed_05": float(f1_fixed),
        "f1_guarded": float(f1_grd),
        "collapsed_fixed_05": int(col_fixed),
        "collapsed_guarded": int(col_grd),
        "fpr_at_90rec": _fpr_at_recall(part.y_test, test_probs, 0.90),
        "fpr_at_95rec": _fpr_at_recall(part.y_test, test_probs, 0.95),
    }
    return out, part.y_test, test_probs, th_g


def _bootstrap_ci_kolektor(
    y_true: np.ndarray,
    probs: np.ndarray,
    th_g: float,
    n_boot: int = 2000,
    seed: int = 2026,
) -> dict[str, float]:
    rng = np.random.default_rng(seed)
    pos_idx = np.where(y_true == 1)[0]
    neg_idx = np.where(y_true == 0)[0]
    aucs, prs, f1s_05, f1s_g = [], [], [], []
    for _ in range(n_boot):
        bp = rng.choice(pos_idx, size=len(pos_idx), replace=True)
        bn = rng.choice(neg_idx, size=len(neg_idx), replace=True)
        idx = np.concatenate([bp, bn])
        yt = y_true[idx]
        yp = probs[idx]
        aucs.append(float(roc_auc_score(yt, yp)))
        prs.append(float(average_precision_score(yt, yp)))
        f1s_05.append(float(f1_score(yt, (yp >= 0.50).astype(int), zero_division=0)))
        f1s_g.append(float(f1_score(yt, (yp >= th_g).astype(int), zero_division=0)))
    return {
        "roc_auc_ci_lo": float(np.percentile(aucs, 2.5)),
        "roc_auc_ci_hi": float(np.percentile(aucs, 97.5)),
        "pr_auc_ci_lo": float(np.percentile(prs, 2.5)),
        "pr_auc_ci_hi": float(np.percentile(prs, 97.5)),
        "f1_05_ci_lo": float(np.percentile(f1s_05, 2.5)),
        "f1_05_ci_hi": float(np.percentile(f1s_05, 97.5)),
        "f1_g_ci_lo": float(np.percentile(f1s_g, 2.5)),
        "f1_g_ci_hi": float(np.percentile(f1s_g, 97.5)),
    }


def run_all(cfg: HandcraftedPeersConfig, out_dir: Path) -> None:
    t0 = time.perf_counter()
    operators = ("entropy94", "var94", "std94", "sobel94")
    classifiers = ("lr_dot", "mlp_16_dot")
    seeds = (42, 43, 44)

    # Load all datasets once into RAM (16 targets, ~8689 images 128x128 uint8 -> ~140 MB)
    datasets_data: dict[str, tuple[pd.DataFrame, np.ndarray, Any, Any]] = {}
    mv_key = next(k for k in cfg.matched_split.datasets if k != "kolektorsdd2")
    for ds_name in ("kolektorsdd2", mv_key):
        cls_cfg, cnn_cfg = _load_paired_configs(cfg, ds_name, inverted=False)
        df, imgs = load_metadata_and_images(cls_cfg, cnn_cfg, load_pixels=True)
        datasets_data[ds_name] = (df, imgs, cls_cfg, cnn_cfg)
        logger.info("Loaded %s: %d images", ds_name, len(df))

    # Pre-extract all 4 operators on both datasets
    op_feats: dict[tuple[str, str], np.ndarray] = {}
    for ds_name, (df, imgs, _, _) in datasets_data.items():
        for op in operators:
            op_feats[(ds_name, op)] = _extract_operator(imgs, op, cfg)
    logger.info("Extracted 4 x94 operators in %.1fs", time.perf_counter() - t0)

    # =========================================================================
    # B1: D2 x9 vs x85_only vs Random-Pair |.| Control (3 seeds, KSDD2 + MVTec)
    # =========================================================================
    b1_rows: list[dict[str, Any]] = []
    boot_rows: list[dict[str, Any]] = []

    for ds_name, (df, _, cls_cfg, cnn_cfg) in datasets_data.items():
        obj_col = cls_cfg.object_column
        categories = ["full"] if not obj_col else sorted(df[obj_col].unique().tolist())
        for op in operators:
            x94_all = op_feats[(ds_name, op)]
            x85_all = x94_all[:, :85]
            # 3 independent random-pair |.| controls per operator
            rand_sets = [
                np.concatenate(
                    [
                        x85_all,
                        _compute_random_abs_features(
                            x85_all,
                            cfg.descriptor.grid_levels,
                            cfg.descriptor.asymmetry_scales,
                            np.random.default_rng(1000 + r_idx),
                        ),
                    ],
                    axis=1,
                )
                for r_idx in range(3)
            ]

            for cat in categories:
                obj_arg = None if cat == "full" else cat
                for clf in classifiers:
                    for seed in seeds:
                        m85, _, _, _ = _eval_split(x85_all, df, cls_cfg, cnn_cfg, cfg, seed, clf, obj_arg)
                        m94, yt, yp94, th94 = _eval_split(x94_all, df, cls_cfg, cnn_cfg, cfg, seed, clf, obj_arg)

                        # Average across 3 random-pair |.| draws
                        mr_list = [
                            _eval_split(rs, df, cls_cfg, cnn_cfg, cfg, seed, clf, obj_arg)[0]
                            for rs in rand_sets
                        ]
                        mr_mean = {
                            k: float(np.mean([m[k] for m in mr_list]))
                            for k in ("roc_auc", "pr_auc", "f1_fixed_05", "f1_guarded", "fpr_at_90rec", "fpr_at_95rec")
                        }

                        for variant_name, m in (
                            ("x85_only", m85),
                            ("x94_d2", m94),
                            ("x94_rand_abs_mean3", mr_mean),
                        ):
                            b1_rows.append(
                                {
                                    "dataset": ds_name,
                                    "category": cat,
                                    "operator": op,
                                    "classifier": clf,
                                    "seed": seed,
                                    "variant": variant_name,
                                    "roc_auc": round(m["roc_auc"], 6),
                                    "pr_auc": round(m["pr_auc"], 6),
                                    "f1_fixed_05": round(m["f1_fixed_05"], 6),
                                    "f1_guarded": round(m["f1_guarded"], 6),
                                    "fpr_at_90rec": round(m["fpr_at_90rec"], 6),
                                    "fpr_at_95rec": round(m["fpr_at_95rec"], 6),
                                }
                            )

                        # Bootstrap 95% CI on KolektorSDD2 test set (seed 42-44, x94_d2)
                        if ds_name == "kolektorsdd2":
                            ci = _bootstrap_ci_kolektor(yt, yp94, th94, n_boot=2000, seed=2000 + seed)
                            boot_rows.append(
                                {
                                    "operator": op,
                                    "classifier": clf,
                                    "seed": seed,
                                    "roc_auc": round(m94["roc_auc"], 6),
                                    "pr_auc": round(m94["pr_auc"], 6),
                                    "f1_fixed_05": round(m94["f1_fixed_05"], 6),
                                    "f1_guarded": round(m94["f1_guarded"], 6),
                                    "fpr_at_90rec": round(m94["fpr_at_90rec"], 6),
                                    "fpr_at_95rec": round(m94["fpr_at_95rec"], 6),
                                    **{k: round(v, 6) for k, v in ci.items()},
                                }
                            )

    _write_csv(out_dir / "b1_d2_vs_random_abs.csv", b1_rows)
    _write_csv(out_dir / "b3_kolektor_bootstrap_ci.csv", boot_rows)
    logger.info("Finished B1 & B3 in %.1fs", time.perf_counter() - t0)

    # =========================================================================
    # B2: Trivial + Classical Baselines (Mean94, Raw16x16, LBP, HOG)
    # =========================================================================
    b2_rows: list[dict[str, Any]] = []
    for ds_name, (df, imgs, cls_cfg, cnn_cfg) in datasets_data.items():
        obj_col = cls_cfg.object_column
        categories = ["full"] if not obj_col else sorted(df[obj_col].unique().tolist())
        logger.info("Extracting B2 baselines on %s...", ds_name)
        base_feats = {
            "mean94": _compute_mean94(imgs, cfg),
            "raw_16x16": _compute_raw16x16(imgs),
            "lbp_4x4": _compute_lbp_grid(imgs),
            "hog_128": _compute_hog_128(imgs),
        }
        for bname, x_all in base_feats.items():
            for cat in categories:
                obj_arg = None if cat == "full" else cat
                for clf in classifiers:
                    for seed in seeds:
                        m, _, _, _ = _eval_split(x_all, df, cls_cfg, cnn_cfg, cfg, seed, clf, obj_arg)
                        b2_rows.append(
                            {
                                "dataset": ds_name,
                                "category": cat,
                                "baseline": bname,
                                "n_features": int(x_all.shape[1]),
                                "classifier": clf,
                                "seed": seed,
                                "roc_auc": round(m["roc_auc"], 6),
                                "pr_auc": round(m["pr_auc"], 6),
                                "f1_fixed_05": round(m["f1_fixed_05"], 6),
                                "f1_guarded": round(m["f1_guarded"], 6),
                                "collapsed_guarded": int(m["collapsed_guarded"]),
                                "fpr_at_90rec": round(m["fpr_at_90rec"], 6),
                                "fpr_at_95rec": round(m["fpr_at_95rec"], 6),
                            }
                        )

    _write_csv(out_dir / "b2_trivial_classical_baselines.csv", b2_rows)
    logger.info("Finished B2 in %.1fs", time.perf_counter() - t0)

    # =========================================================================
    # B4: Realistic Gain/Contrast Shift (alpha*I + beta) on MVTec AD (seed 42)
    # =========================================================================
    b4_rows: list[dict[str, Any]] = []
    df_mv, imgs_mv, cls_mv, cnn_mv = datasets_data[mv_key]
    mv_obj_col = cls_mv.object_column
    mv_cats = sorted(df_mv[mv_obj_col].unique().tolist())
    shifts = (
        ("std", 1.0, 0.0),
        ("gain_0.7", 0.7, 0.0),
        ("gain_1.3", 1.3, 0.0),
        ("gain_0.8_bias_30", 0.8, 30.0),
    )
    shifted_imgs = {
        sname: np.clip(np.rint(alpha * imgs_mv.astype(np.float64) + beta), 0, 255).astype(np.uint8)
        for sname, alpha, beta in shifts
    }
    for op in operators:
        x_std_all = op_feats[(mv_key, op)]
        x_shift_map = {
            sname: (x_std_all if sname == "std" else _extract_operator(sim, op, cfg))
            for sname, sim in shifted_imgs.items()
        }
        for cat in mv_cats:
            part_std = build_partition_from_features(
                df_meta=df_mv,
                X_all_features=x_std_all,
                cls_cfg=cls_mv,
                cnn_cfg=cnn_mv,
                object_name=cat,
                seed=42,
                val_size_override=cfg.matched_split.val_size,
            )
            model = build_seeded_classifier("mlp_16_dot", cls_mv, 42, dt_pass_seed=cfg.matched_split.dt_pass_seed)
            model.fit(part_std.X_train, part_std.y_train)
            val_probs = np.asarray(model.predict_proba(part_std.X_val)[:, 1], dtype=np.float64)
            th_g = float(select_decision_threshold(part_std.y_val, val_probs, "val_f1_guarded", cfg.thresholds).threshold)

            for sname, _, _ in shifts:
                part_sh = build_partition_from_features(
                    df_meta=df_mv,
                    X_all_features=x_shift_map[sname],
                    cls_cfg=cls_mv,
                    cnn_cfg=cnn_mv,
                    object_name=cat,
                    seed=42,
                    val_size_override=cfg.matched_split.val_size,
                )
                probs = np.asarray(model.predict_proba(part_sh.X_test)[:, 1], dtype=np.float64)
                _, _, _, _, f1_g, roc_auc, _, _, col_g = _evaluate_binary_predictions(
                    part_sh.y_test, probs, th_g
                )
                b4_rows.append(
                    {
                        "operator": op,
                        "category": cat,
                        "shift": sname,
                        "roc_auc": round(float(roc_auc), 6),
                        "f1_guarded": round(float(f1_g), 6),
                        "collapsed_guarded": int(col_g),
                    }
                )

    _write_csv(out_dir / "b4_gain_contrast_shift_mvtec.csv", b4_rows)
    logger.info("Finished ALL Q2 CPU controls in %.1fs", time.perf_counter() - t0)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run Q2 rigor CPU controls.")
    parser.add_argument("--config", type=Path, default=Path("configs/rigor/handcrafted_peers.toml"))
    parser.add_argument("--output-dir", type=Path, default=Path("results/rigor/q2_controls"))
    args = parser.parse_args(argv)
    configure_logging()
    cfg = load_handcrafted_peers_config(args.config, PROJECT_ROOT)
    out_dir = args.output_dir if args.output_dir.is_absolute() else (PROJECT_ROOT / args.output_dir).resolve()
    run_all(cfg, out_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
