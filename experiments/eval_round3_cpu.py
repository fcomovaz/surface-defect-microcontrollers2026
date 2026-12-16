"""Round-3 Q2 CPU micro-controls:
1. Mean85 (85D pyramid-only intensity mean, 3 seeds on KolektorSDD2 and MVTec AD) to
   separate cell-operator choice from x9 pairwise contrast.
2. Empirical D2 flip/180-deg rotation invariance test: compare x9_D2 vs x9_rand
   (9D-only classifiers + full feature drift) when test images undergo HFlip, VFlip,
   or Rot180 on MVTec AD (seed 42).
3. Per-image z-score normalization under gain/contrast shift (alpha*I + beta) on
   KolektorSDD2 (seed 42, Folded-MLP-16) for all 4 operators.

Usage:
    .\.venv\Scripts\python.exe -m experiments.eval_round3_cpu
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

from configs.logging import configure_logging, logger
from experiments.eval_cpu_controls import (
    _compute_mean94,
    _compute_random_abs_features,
    _eval_split,
    _extract_operator,
)
from experiments.eval_round2_cpu import _per_image_zscore_u8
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


def run_all(cfg: HandcraftedPeersConfig, out_dir: Path) -> None:
    t0 = time.perf_counter()
    operators = ("entropy94", "var94", "std94", "sobel94")
    classifiers = ("lr_dot", "mlp_16_dot")
    seeds = (42, 43, 44)

    mv_key = next(k for k in cfg.matched_split.datasets if k != "kolektorsdd2")
    cls_kol, cnn_kol = _load_paired_configs(cfg, "kolektorsdd2", inverted=False)
    df_kol, imgs_kol = load_metadata_and_images(cls_kol, cnn_kol, load_pixels=True)
    cls_mv, cnn_mv = _load_paired_configs(cfg, mv_key, inverted=False)
    df_mv, imgs_mv = load_metadata_and_images(cls_mv, cnn_mv, load_pixels=True)
    mv_cats = sorted(df_mv[cls_mv.object_column].unique().tolist())

    # 1. Mean85 (pyramid-only mean intensity, 3 seeds, KSDD2 + MVTec AD)
    m85_rows: list[dict[str, Any]] = []
    for ds_name, df, imgs, cls_c, cnn_c, cats in (
        ("kolektorsdd2", df_kol, imgs_kol, cls_kol, cnn_kol, [None]),
        (mv_key, df_mv, imgs_mv, cls_mv, cnn_mv, mv_cats),
    ):
        mean85 = _compute_mean94(imgs, cfg)[:, :85]
        for cat in cats:
            for clf in classifiers:
                for seed in seeds:
                    m, _, _, _ = _eval_split(mean85, df, cls_c, cnn_c, cfg, seed, clf, cat)
                    m85_rows.append(
                        {
                            "dataset": ds_name,
                            "category": "full" if cat is None else cat,
                            "classifier": clf,
                            "seed": seed,
                            "roc_auc": round(m["roc_auc"], 6),
                            "pr_auc": round(m["pr_auc"], 6),
                            "f1_fixed_05": round(m["f1_fixed_05"], 6),
                            "f1_guarded": round(m["f1_guarded"], 6),
                            "collapsed_guarded": int(m["collapsed_guarded"]),
                        }
                    )
    _write_csv(out_dir / "r5_mean85_baseline.csv", m85_rows)
    logger.info("Finished Mean85 in %.1fs", time.perf_counter() - t0)

    # 2. Empirical D2 flip / 180-deg rotation invariance: x9_D2 vs x9_rand on MVTec AD (seed 42)
    # Transforms on [N, 128, 128]
    transforms = {
        "orig": imgs_mv,
        "hflip": imgs_mv[:, :, ::-1].copy(),
        "vflip": imgs_mv[:, ::-1, :].copy(),
        "rot180": imgs_mv[:, ::-1, ::-1].copy(),
    }
    inv_rows: list[dict[str, Any]] = []
    for op in operators:
        x_orig = _extract_operator(transforms["orig"], op, cfg)
        x85_orig = x_orig[:, :85]
        x9_d2_orig = x_orig[:, 85:]
        # Fixed random pairing (seed 1000) applied identically to orig and transformed x85
        # Build pairing indices once via rng(1000)
        x9_rnd_map: dict[str, np.ndarray] = {}
        x9_d2_map: dict[str, np.ndarray] = {}
        for tname, tim in transforms.items():
            xt = x_orig if tname == "orig" else _extract_operator(tim, op, cfg)
            x9_d2_map[tname] = xt[:, 85:]
            x9_rnd_map[tname] = _compute_random_abs_features(
                xt[:, :85],
                cfg.descriptor.grid_levels,
                cfg.descriptor.asymmetry_scales,
                np.random.default_rng(1000),
            )

        for variant_name, feat_map in (("x9_d2", x9_d2_map), ("x9_rand", x9_rnd_map)):
            for tname in ("orig", "hflip", "vflip", "rot180"):
                max_drift = float(np.max(np.abs(feat_map[tname] - feat_map["orig"])))
                mean_drift = float(np.mean(np.abs(feat_map[tname] - feat_map["orig"])))
                aucs, f1s = [], []
                for cat in mv_cats:
                    p_tr = build_partition_from_features(
                        df_meta=df_mv,
                        X_all_features=feat_map["orig"],
                        cls_cfg=cls_mv,
                        cnn_cfg=cnn_mv,
                        object_name=cat,
                        seed=42,
                        val_size_override=cfg.matched_split.val_size,
                    )
                    model = build_seeded_classifier("lr_dot", cls_mv, 42, dt_pass_seed=cfg.matched_split.dt_pass_seed)
                    model.fit(p_tr.X_train, p_tr.y_train)
                    vp = np.asarray(model.predict_proba(p_tr.X_val)[:, 1], dtype=np.float64)
                    th = float(select_decision_threshold(p_tr.y_val, vp, "val_f1_guarded", cfg.thresholds).threshold)

                    p_te = build_partition_from_features(
                        df_meta=df_mv,
                        X_all_features=feat_map[tname],
                        cls_cfg=cls_mv,
                        cnn_cfg=cnn_mv,
                        object_name=cat,
                        seed=42,
                        val_size_override=cfg.matched_split.val_size,
                    )
                    probs = np.asarray(model.predict_proba(p_te.X_test)[:, 1], dtype=np.float64)
                    _, _, _, _, f1_g, auc, _, _, _ = _evaluate_binary_predictions(p_te.y_test, probs, th)
                    aucs.append(auc)
                    f1s.append(f1_g)
                inv_rows.append(
                    {
                        "operator": op,
                        "variant": variant_name,
                        "transform": tname,
                        "max_abs_drift": round(max_drift, 12),
                        "mean_abs_drift": round(mean_drift, 8),
                        "mvtec_auc_macro": round(float(np.mean(aucs)), 6),
                        "mvtec_f1_macro": round(float(np.mean(f1s)), 6),
                    }
                )
    _write_csv(out_dir / "r6_d2_vs_rand_flip_invariance.csv", inv_rows)
    logger.info("Finished D2 flip/rot180 invariance test in %.1fs", time.perf_counter() - t0)

    # 3. Gain/contrast shift on KolektorSDD2: raw vs per-image z-score (seed 42, MLP-16)
    shifts = (
        ("std", 1.0, 0.0),
        ("gain_0.7", 0.7, 0.0),
        ("gain_1.3", 1.3, 0.0),
        ("gain_0.8_bias_30", 0.8, 30.0),
    )
    raw_shifts = {
        sname: np.clip(np.rint(alpha * imgs_kol.astype(np.float64) + beta), 0, 255).astype(np.uint8)
        for sname, alpha, beta in shifts
    }
    # Mask z-score strictly to non-zero pixels on KSDD2 OR full image (test full-image z-score matching MVTec)
    z_shifts = {sname: _per_image_zscore_u8(im) for sname, im in raw_shifts.items()}

    z_rows: list[dict[str, Any]] = []
    for norm_mode, shift_dict in (("raw", raw_shifts), ("zscore", z_shifts)):
        for op in operators:
            x_map = {sname: _extract_operator(im, op, cfg) for sname, im in shift_dict.items()}
            p_std = build_partition_from_features(
                df_meta=df_kol,
                X_all_features=x_map["std"],
                cls_cfg=cls_kol,
                cnn_cfg=cnn_kol,
                object_name=None,
                seed=42,
                val_size_override=cfg.matched_split.val_size,
            )
            model = build_seeded_classifier("mlp_16_dot", cls_kol, 42, dt_pass_seed=cfg.matched_split.dt_pass_seed)
            model.fit(p_std.X_train, p_std.y_train)
            vp = np.asarray(model.predict_proba(p_std.X_val)[:, 1], dtype=np.float64)
            th = float(select_decision_threshold(p_std.y_val, vp, "val_f1_guarded", cfg.thresholds).threshold)
            for sname, _, _ in shifts:
                p_sh = build_partition_from_features(
                    df_meta=df_kol,
                    X_all_features=x_map[sname],
                    cls_cfg=cls_kol,
                    cnn_cfg=cnn_kol,
                    object_name=None,
                    seed=42,
                    val_size_override=cfg.matched_split.val_size,
                )
                probs = np.asarray(model.predict_proba(p_sh.X_test)[:, 1], dtype=np.float64)
                _, _, _, _, f1_g, auc, _, _, col_g = _evaluate_binary_predictions(p_sh.y_test, probs, th)
                z_rows.append(
                    {
                        "norm_mode": norm_mode,
                        "operator": op,
                        "shift": sname,
                        "roc_auc": round(float(auc), 6),
                        "f1_guarded": round(float(f1_g), 6),
                        "collapsed_guarded": int(col_g),
                    }
                )
    _write_csv(out_dir / "r7_gain_shift_ksdd2.csv", z_rows)
    logger.info("Finished ALL Round-3 CPU controls in %.1fs", time.perf_counter() - t0)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run Round-3 Q2 CPU controls.")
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
