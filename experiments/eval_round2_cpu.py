"""Round-2 Q2 rigor CPU controls:
1. Content-masked random-pair |.| control on KolektorSDD2 (restricting random pairs
   to non-zero foreground cells so padding geometry does not confound D2 vs random),
   including across-pairing SD and 2000-resample paired test-set bootstrap 95% CI.
2. LBP sanity check on KolektorSDD2 (verify non-zero variance and test 8x8 / content ROI).
3. Per-image affine normalization (z-score rescaled to [0, 255]) under gain/contrast
   shifts (alpha*I + beta) on MVTec AD (seed 42, Folded-MLP-16).

Usage:
    .\.venv\Scripts\python.exe -m experiments.eval_round2_cpu
"""

from __future__ import annotations

import argparse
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
from skimage.feature import local_binary_pattern
from sklearn.metrics import roc_auc_score

from configs.logging import configure_logging, logger
from experiments.eval_cpu_controls import (
    _eval_split,
    _extract_operator,
    _split_x85_by_scale,
)
from src.models.handcrafted_peers_eval import (
    HandcraftedPeersConfig,
    _evaluate_binary_predictions,
    _load_paired_configs,
    build_partition_from_features,
    load_handcrafted_peers_config,
    load_metadata_and_images,
)
from src.models.rigor_tabular import build_seeded_classifier, select_decision_threshold


def _write_csv(path: Path, rows: Sequence[Mapping[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        return
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


def _compute_content_masked_random_abs(
    x85: np.ndarray,
    active_masks: dict[int, np.ndarray],
    grid_levels: Sequence[int],
    asymmetry_scales: Sequence[int],
    rng: np.random.Generator,
) -> np.ndarray:
    """Compute 9 random-pair |M_a - M_b| features restricted strictly to active (non-padded) cells."""
    scales = _split_x85_by_scale(x85, grid_levels)
    n_samples = x85.shape[0]
    feats = np.zeros((n_samples, len(asymmetry_scales) * 3), dtype=np.float64)
    col = 0
    for g in asymmetry_scales:
        mat = scales[g].reshape(n_samples, g * g)
        active_idx = np.where(active_masks[g])[0]
        k = len(active_idx)
        for _ in range(3):
            # Random derangement on active cells only (no self-pairs, no padded cells)
            perm = active_idx.copy()
            for _attempt in range(50):
                rng.shuffle(perm)
                if not np.any(perm == active_idx):
                    break
            if np.any(perm == active_idx):
                perm = np.roll(active_idx, 1)
            # Average over g^2 (matching Eq. 1-3 normalization) or k; scaling is absorbed by StandardScaler
            feats[:, col] = np.mean(np.abs(mat[:, active_idx] - mat[:, perm]), axis=1)
            col += 1
    return feats


def _paired_bootstrap_auc_diff(
    y_true: np.ndarray,
    probs_a: np.ndarray,
    probs_b: np.ndarray,
    n_boot: int = 2000,
    seed: int = 2026,
) -> tuple[float, float, float]:
    """Stratified paired bootstrap 95% CI for AUC(a) - AUC(b)."""
    rng = np.random.default_rng(seed)
    pos_idx = np.where(y_true == 1)[0]
    neg_idx = np.where(y_true == 0)[0]
    diffs = np.empty(n_boot, dtype=np.float64)
    for i in range(n_boot):
        bp = rng.choice(pos_idx, size=len(pos_idx), replace=True)
        bn = rng.choice(neg_idx, size=len(neg_idx), replace=True)
        idx = np.concatenate([bp, bn])
        yt = y_true[idx]
        diffs[i] = float(roc_auc_score(yt, probs_a[idx]) - roc_auc_score(yt, probs_b[idx]))
    return (
        float(np.mean(diffs)),
        float(np.percentile(diffs, 2.5)),
        float(np.percentile(diffs, 97.5)),
    )


def _per_image_zscore_u8(imgs: np.ndarray) -> np.ndarray:
    """MCU-cheap per-image mean/std normalization mapped to uint8 [0, 255] (mean=128, std=40)."""
    x = imgs.astype(np.float64)
    mu = x.mean(axis=(1, 2), keepdims=True)
    sd = x.std(axis=(1, 2), keepdims=True)
    sd = np.where(sd < 1e-6, 1.0, sd)
    z = (x - mu) / sd
    out = np.clip(np.rint(z * 40.0 + 128.0), 0, 255).astype(np.uint8)
    return out


def run_all(cfg: HandcraftedPeersConfig, out_dir: Path) -> None:
    t0 = time.perf_counter()
    operators = ("entropy94", "var94", "std94", "sobel94")
    classifiers = ("lr_dot", "mlp_16_dot")
    seeds = (42, 43, 44)

    # 1. Load KolektorSDD2
    cls_kol, cnn_kol = _load_paired_configs(cfg, "kolektorsdd2", inverted=False)
    df_kol, imgs_kol = load_metadata_and_images(cls_kol, cnn_kol, load_pixels=True)
    logger.info("Loaded kolektorsdd2: %d images", len(df_kol))

    # Identify active (non-padded) cells per scale directly from pixel support (std > 0 across dataset)
    pixel_active = imgs_kol.max(axis=0) > 0  # [128, 128]
    active_masks: dict[int, np.ndarray] = {}
    for g in cfg.descriptor.asymmetry_scales:
        m = 128 // g
        mask_g = np.zeros((g, g), dtype=bool)
        for r in range(g):
            for c in range(g):
                mask_g[r, c] = bool(pixel_active[r * m : (r + 1) * m, c * m : (c + 1) * m].any())
        active_masks[g] = mask_g.reshape(-1)
        logger.info("KSDD2 scale %dx%d active content cells: %d / %d", g, g, int(mask_g.sum()), g * g)

    # R1: Content-masked random-pair |.| control on KolektorSDD2
    r1_rows: list[dict[str, Any]] = []
    for op in operators:
        x94 = _extract_operator(imgs_kol, op, cfg)
        x85 = x94[:, :85]
        masked_rand_sets = [
            np.concatenate(
                [
                    x85,
                    _compute_content_masked_random_abs(
                        x85,
                        active_masks,
                        cfg.descriptor.grid_levels,
                        cfg.descriptor.asymmetry_scales,
                        np.random.default_rng(3000 + r_idx),
                    ),
                ],
                axis=1,
            )
            for r_idx in range(3)
        ]

        for clf in classifiers:
            auc_85_s, auc_d2_s, auc_rm_s, auc_rm_pair_sds = [], [], [], []
            f1_85_s, f1_d2_s, f1_rm_s = [], [], []
            ci_lo_42 = ci_hi_42 = diff_42 = 0.0
            for seed in seeds:
                m85, _, _, _ = _eval_split(x85, df_kol, cls_kol, cnn_kol, cfg, seed, clf, None)
                m94, yt, yp94, _ = _eval_split(x94, df_kol, cls_kol, cnn_kol, cfg, seed, clf, None)
                rm_res = [
                    _eval_split(rs, df_kol, cls_kol, cnn_kol, cfg, seed, clf, None)
                    for rs in masked_rand_sets
                ]
                rm_aucs = [r[0]["roc_auc"] for r in rm_res]
                rm_f1s = [r[0]["f1_guarded"] for r in rm_res]
                auc_85_s.append(m85["roc_auc"])
                auc_d2_s.append(m94["roc_auc"])
                auc_rm_s.append(float(np.mean(rm_aucs)))
                auc_rm_pair_sds.append(float(np.std(rm_aucs, ddof=1)))
                f1_85_s.append(m85["f1_guarded"])
                f1_d2_s.append(m94["f1_guarded"])
                f1_rm_s.append(float(np.mean(rm_f1s)))
                if seed == 42:
                    # Paired bootstrap against mean probability across the 3 masked random pairings
                    yp_rm_mean = np.mean([r[2] for r in rm_res], axis=0)
                    diff_42, ci_lo_42, ci_hi_42 = _paired_bootstrap_auc_diff(
                        yt, yp94, yp_rm_mean, n_boot=2000, seed=4042
                    )

            r1_rows.append(
                {
                    "operator": op,
                    "classifier": clf,
                    "auc_x85": round(float(np.mean(auc_85_s)), 6),
                    "auc_rand_masked": round(float(np.mean(auc_rm_s)), 6),
                    "auc_rand_pair_sd": round(float(np.mean(auc_rm_pair_sds)), 6),
                    "auc_d2": round(float(np.mean(auc_d2_s)), 6),
                    "delta_d2_vs_rand_masked": round(float(np.mean(auc_d2_s) - np.mean(auc_rm_s)), 6),
                    "s42_boot_diff_mean": round(diff_42, 6),
                    "s42_boot_ci_lo": round(ci_lo_42, 6),
                    "s42_boot_ci_hi": round(ci_hi_42, 6),
                    "f1_x85": round(float(np.mean(f1_85_s)), 6),
                    "f1_rand_masked": round(float(np.mean(f1_rm_s)), 6),
                    "f1_d2": round(float(np.mean(f1_d2_s)), 6),
                }
            )
    _write_csv(out_dir / "r1_ksdd2_content_masked_random.csv", r1_rows)
    logger.info("Finished R1 content-masked random control in %.1fs", time.perf_counter() - t0)

    # R2: LBP sanity check on KolektorSDD2 (8x8 grid + content-only crop [:, 41:87])
    n_kol = imgs_kol.shape[0]
    lbp_8x8 = np.zeros((n_kol, 64 * 10), dtype=np.float64)
    lbp_crop = np.zeros((n_kol, 16 * 10), dtype=np.float64)
    for i in range(n_kol):
        code = local_binary_pattern(imgs_kol[i], P=8, R=1, method="uniform").astype(np.int32)
        # 8x8 grid on full canvas
        idx = 0
        for r in range(8):
            for c in range(8):
                h = np.bincount(code[r * 16 : (r + 1) * 16, c * 16 : (c + 1) * 16].ravel(), minlength=10)
                lbp_8x8[i, idx : idx + 10] = h / 256.0
                idx += 10
        # 8x2 grid restricted to central content strip (cols 42..86)
        strip = code[:, 42:86]
        idx = 0
        for r in range(8):
            for c in range(2):
                cell = strip[r * 16 : (r + 1) * 16, c * 22 : (c + 1) * 22]
                h = np.bincount(cell.ravel(), minlength=10)
                lbp_crop[i, idx : idx + 10] = h / float(cell.size)
                idx += 10

    r2_rows: list[dict[str, Any]] = []
    for name, feats in (("lbp_8x8_full", lbp_8x8), ("lbp_8x2_crop", lbp_crop)):
        for clf in classifiers:
            aucs, f1s = [], []
            for seed in seeds:
                m, _, _, _ = _eval_split(feats, df_kol, cls_kol, cnn_kol, cfg, seed, clf, None)
                aucs.append(m["roc_auc"])
                f1s.append(m["f1_guarded"])
            r2_rows.append(
                {
                    "variant": name,
                    "n_features": int(feats.shape[1]),
                    "classifier": clf,
                    "roc_auc_mean": round(float(np.mean(aucs)), 6),
                    "f1_guarded_mean": round(float(np.mean(f1s)), 6),
                    "nonzero_var_dims": int((feats.std(axis=0) > 1e-9).sum()),
                }
            )
    _write_csv(out_dir / "r2_lbp_sanity_ksdd2.csv", r2_rows)
    logger.info("Finished R2 LBP sanity check in %.1fs", time.perf_counter() - t0)

    # R3: Per-image z-score normalization mitigation for gain/contrast shift on MVTec AD (seed 42)
    mv_key = next(k for k in cfg.matched_split.datasets if k != "kolektorsdd2")
    cls_mv, cnn_mv = _load_paired_configs(cfg, mv_key, inverted=False)
    df_mv, imgs_mv = load_metadata_and_images(cls_mv, cnn_mv, load_pixels=True)
    mv_cats = sorted(df_mv[cls_mv.object_column].unique().tolist())

    shifts = (
        ("std", 1.0, 0.0),
        ("gain_0.7", 0.7, 0.0),
        ("gain_1.3", 1.3, 0.0),
        ("gain_0.8_bias_30", 0.8, 30.0),
    )
    shifted_z = {
        sname: _per_image_zscore_u8(
            np.clip(np.rint(alpha * imgs_mv.astype(np.float64) + beta), 0, 255).astype(np.uint8)
        )
        for sname, alpha, beta in shifts
    }
    r3_rows: list[dict[str, Any]] = []
    for op in operators:
        x_map = {sname: _extract_operator(sim, op, cfg) for sname, sim in shifted_z.items()}
        for cat in mv_cats:
            part_std = build_partition_from_features(
                df_meta=df_mv,
                X_all_features=x_map["std"],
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
                    X_all_features=x_map[sname],
                    cls_cfg=cls_mv,
                    cnn_cfg=cnn_mv,
                    object_name=cat,
                    seed=42,
                    val_size_override=cfg.matched_split.val_size,
                )
                probs = np.asarray(model.predict_proba(part_sh.X_test)[:, 1], dtype=np.float64)
                _, _, _, _, f1_g, roc_auc, _, _, col_g = _evaluate_binary_predictions(part_sh.y_test, probs, th_g)
                r3_rows.append(
                    {
                        "operator": op,
                        "category": cat,
                        "shift": sname,
                        "roc_auc": round(float(roc_auc), 6),
                        "f1_guarded": round(float(f1_g), 6),
                        "collapsed_guarded": int(col_g),
                    }
                )
    _write_csv(out_dir / "r3_gain_shift_zscore_mvtec.csv", r3_rows)
    logger.info("Finished ALL Round-2 CPU controls in %.1fs", time.perf_counter() - t0)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run Round-2 Q2 CPU controls.")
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
