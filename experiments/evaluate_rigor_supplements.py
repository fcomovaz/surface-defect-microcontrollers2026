"""Empirical Proposition 1 (D2/C4/Z2) verification and 16x16 finer-grid ablation on KolektorSDD2.

Usage (PowerShell from `code/`):
    .\\.venv\\Scripts\\python.exe -m experiments.evaluate_rigor_supplements --config configs/rigor/supplements.toml
"""

from __future__ import annotations

import argparse
import csv
from dataclasses import dataclass
import json
import logging
from pathlib import Path
import statistics
import sys
import time
import tomllib
from typing import Mapping, Sequence

import numpy as np
from PIL import Image
from sklearn.metrics import balanced_accuracy_score, f1_score, average_precision_score, roc_auc_score
from sklearn.model_selection import StratifiedShuffleSplit

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from configs.logging import configure_logging, logger
from src.features.asymmetry_maps import compute_asymmetry_features
from src.features.entropy_maps import build_entropy_plan, compute_entropy_features
from src.models.descriptor_classifier import LinearDotCoreClassifier
from src.models.mlp_dot import MlpDotCoreClassifier


@dataclass(frozen=True, slots=True)
class SupplementsConfig:
    """Immutable validated configuration for supplemental Q1 rigor checks."""

    project_root: Path
    mvtec_preprocessed_dir: Path
    kolektor_preprocessed_dir: Path
    results_dir: Path
    bins: int
    image_size: int
    seeds: tuple[int, ...]
    val_ratio: float
    float_precision: int
    mvtec_categories: tuple[str, ...]
    samples_per_category: int
    sym_grid_levels: tuple[int, ...]
    sym_asym_scales: tuple[int, ...]
    sym_tolerance: float
    base_grid_levels: tuple[int, ...]
    base_asym_scales: tuple[int, ...]
    fine_grid_levels: tuple[int, ...]
    fine_asym_scales: tuple[int, ...]
    lr_C: float
    lr_solver: str
    lr_max_iter: int
    mlp_hidden_dim: int
    mlp_epochs: int
    mlp_learning_rate: float
    mlp_weight_decay: float
    mlp_dropout: float
    mlp_train_threads: int


def load_supplements_config(config_path: Path, project_root: Path) -> SupplementsConfig:
    """Load and validate TOML configuration for supplemental rigor experiments."""
    resolved = (project_root / config_path).resolve()
    if not resolved.is_file():
        raise FileNotFoundError(f"Config not found: {resolved}")
    with resolved.open("rb") as f:
        raw = tomllib.load(f)

    root = raw["supplements"]
    base_path = (project_root / str(root["base_config"])).resolve()
    if not base_path.is_file():
        raise FileNotFoundError(f"Base config not found: {base_path}")
    with base_path.open("rb") as f:
        base_raw = tomllib.load(f)

    datasets = base_raw["datasets"]
    mvtec_dir = (project_root / str(datasets["mvtecad"]["output_path"])).resolve()
    kolektor_dir = (project_root / str(datasets["kolektorsdd2"]["output_path"])).resolve()

    sym = root["symmetry_check"]
    fg = root["finer_grid"]

    return SupplementsConfig(
        project_root=project_root,
        mvtec_preprocessed_dir=mvtec_dir,
        kolektor_preprocessed_dir=kolektor_dir,
        results_dir=(project_root / str(root["results_dir"])).resolve(),
        bins=int(root["bins"]),
        image_size=int(root["image_size"]),
        seeds=tuple(int(s) for s in root["seeds"]),
        val_ratio=float(root["val_ratio"]),
        float_precision=int(root["float_precision"]),
        mvtec_categories=tuple(str(c) for c in sym["mvtec_categories"]),
        samples_per_category=int(sym["samples_per_category"]),
        sym_grid_levels=tuple(int(g) for g in sym["grid_levels"]),
        sym_asym_scales=tuple(int(g) for g in sym["asymmetry_scales"]),
        sym_tolerance=float(sym["tolerance"]),
        base_grid_levels=tuple(int(g) for g in fg["base_grid_levels"]),
        base_asym_scales=tuple(int(g) for g in fg["base_asymmetry_scales"]),
        fine_grid_levels=tuple(int(g) for g in fg["fine_grid_levels"]),
        fine_asym_scales=tuple(int(g) for g in fg["fine_asymmetry_scales"]),
        lr_C=float(fg["lr_C"]),
        lr_solver=str(fg["lr_solver"]),
        lr_max_iter=int(fg["lr_max_iter"]),
        mlp_hidden_dim=int(fg["mlp_hidden_dim"]),
        mlp_epochs=int(fg["mlp_epochs"]),
        mlp_learning_rate=float(fg["mlp_learning_rate"]),
        mlp_weight_decay=float(fg["mlp_weight_decay"]),
        mlp_dropout=float(fg["mlp_dropout"]),
        mlp_train_threads=int(fg["mlp_train_threads"]),
    )


def _extract_descriptor(
    images: np.ndarray,
    grid_levels: Sequence[int],
    asym_scales: Sequence[int],
    bins: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Extract (E_pyramid, A_asym, X_concat) for uint8 images [N, H, W]."""
    plan = build_entropy_plan(
        int(images.shape[1]),
        grid_levels,
        bins,
        backend="numpy_finest_pyramid",
    )
    e_feat = compute_entropy_features(images, grid_levels, bins, plan=plan)
    entropy_by_scale: dict[int, np.ndarray] = {}
    offset = 0
    for g in grid_levels:
        count = g * g
        entropy_by_scale[g] = e_feat[:, offset : offset + count]
        offset += count
    a_feat = compute_asymmetry_features(entropy_by_scale, asym_scales)
    return e_feat, a_feat, np.concatenate([e_feat, a_feat], axis=1)


def _permute_entropy_pyramid(
    e_feat: np.ndarray,
    grid_levels: Sequence[int],
    transform: str,
) -> np.ndarray:
    """Apply exact cell permutation P_T on flattened entropy pyramid [N, sum(g^2)]."""
    parts: list[np.ndarray] = []
    offset = 0
    for g in grid_levels:
        count = g * g
        grid = e_feat[:, offset : offset + count].reshape(-1, g, g)
        if transform == "sigma_v":
            perm = grid[:, :, ::-1]
        elif transform == "sigma_h":
            perm = grid[:, ::-1, :]
        elif transform == "c2":
            perm = grid[:, ::-1, ::-1]
        elif transform == "r90":
            perm = np.rot90(grid, k=1, axes=(1, 2))
        else:
            raise ValueError(f"Unknown transform: {transform}")
        parts.append(perm.reshape(-1, count))
        offset += count
    return np.concatenate(parts, axis=1)


def run_proposition1_empirical_check(cfg: SupplementsConfig) -> dict[str, object]:
    """Verify Proposition 1 (D2, C4, Z2) numerically on real unpadded MVTec AD images."""
    imgs: list[np.ndarray] = []
    for cat in cfg.mvtec_categories:
        cat_dir = cfg.mvtec_preprocessed_dir / cat
        pngs = sorted(p for p in cat_dir.rglob("*.png") if "ground_truth" not in p.parts)
        if not pngs:
            raise FileNotFoundError(f"No PNG images found under {cat_dir}")
        for p in pngs[: cfg.samples_per_category]:
            arr = np.asarray(Image.open(p).convert("L"), dtype=np.uint8)
            imgs.append(arr)

    batch = np.stack(imgs, axis=0)
    logger.info("Running Proposition 1 verification on %d real MVTec AD images...", batch.shape[0])

    e0, a0, x0 = _extract_descriptor(batch, cfg.sym_grid_levels, cfg.sym_asym_scales, cfg.bins)

    transforms: dict[str, np.ndarray] = {
        "sigma_v": batch[:, :, ::-1].copy(),
        "sigma_h": batch[:, ::-1, :].copy(),
        "c2": batch[:, ::-1, ::-1].copy(),
        "r90": np.rot90(batch, k=1, axes=(1, 2)).copy(),
        "polarity_z2": (255 - batch).astype(np.uint8),
    }

    checks: dict[str, dict[str, float | bool]] = {}
    for name, t_batch in transforms.items():
        et, at, xt = _extract_descriptor(t_batch, cfg.sym_grid_levels, cfg.sym_asym_scales, cfg.bins)
        if name in ("sigma_v", "sigma_h", "c2"):
            x9_max_err = float(np.max(np.abs(at - a0)))
            x85_expected = _permute_entropy_pyramid(e0, cfg.sym_grid_levels, name)
            x85_equiv_max_err = float(np.max(np.abs(et - x85_expected)))
            checks[name] = {
                "x9_invariance_max_abs_err": x9_max_err,
                "x85_equivariance_max_abs_err": x85_equiv_max_err,
                "passed": bool(x9_max_err <= cfg.sym_tolerance and x85_equiv_max_err <= cfg.sym_tolerance),
            }
        elif name == "r90":
            # For each scale g in (2, 4, 8): [LR, TB, R180] -> [TB, LR, R180]
            a0_swapped = a0.copy()
            for s_idx in range(len(cfg.sym_asym_scales)):
                base_col = s_idx * 3
                a0_swapped[:, base_col] = a0[:, base_col + 1]
                a0_swapped[:, base_col + 1] = a0[:, base_col]
            x9_c4_max_err = float(np.max(np.abs(at - a0_swapped)))
            x85_expected = _permute_entropy_pyramid(e0, cfg.sym_grid_levels, "r90")
            x85_equiv_max_err = float(np.max(np.abs(et - x85_expected)))
            checks[name] = {
                "x9_c4_doublet_max_abs_err": x9_c4_max_err,
                "x85_equivariance_max_abs_err": x85_equiv_max_err,
                "passed": bool(x9_c4_max_err <= cfg.sym_tolerance and x85_equiv_max_err <= cfg.sym_tolerance),
            }
        elif name == "polarity_z2":
            x94_max_err = float(np.max(np.abs(xt - x0)))
            checks[name] = {
                "x94_z2_invariance_max_abs_err": x94_max_err,
                "passed": bool(x94_max_err <= cfg.sym_tolerance),
            }

    all_passed = all(bool(v["passed"]) for v in checks.values())
    result: dict[str, object] = {
        "n_images": int(batch.shape[0]),
        "n_categories": len(cfg.mvtec_categories),
        "image_size": cfg.image_size,
        "bins": cfg.bins,
        "tolerance": cfg.sym_tolerance,
        "all_passed": all_passed,
        "checks": checks,
    }
    logger.info("Proposition 1 empirical check complete: all_passed=%s", all_passed)
    return result


def _load_kolektor_images(kolektor_dir: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Load preprocessed KolektorSDD2 standard train/test uint8 images and binary labels."""
    def _load_split(split_name: str) -> tuple[np.ndarray, np.ndarray]:
        split_dir = kolektor_dir / split_name
        good_paths = sorted((split_dir / "good").glob("*.png"))
        defect_paths = sorted((split_dir / "defect").glob("*.png"))
        if not good_paths or not defect_paths:
            raise FileNotFoundError(f"Missing good/defect PNGs under {split_dir}")
        imgs: list[np.ndarray] = []
        labels: list[int] = []
        for p in good_paths:
            imgs.append(np.asarray(Image.open(p).convert("L"), dtype=np.uint8))
            labels.append(0)
        for p in defect_paths:
            imgs.append(np.asarray(Image.open(p).convert("L"), dtype=np.uint8))
            labels.append(1)
        return np.stack(imgs, axis=0), np.asarray(labels, dtype=np.int64)

    x_tr, y_tr = _load_split("train")
    x_te, y_te = _load_split("test")
    return x_tr, y_tr, x_te, y_te


def _calibrate_guarded_threshold(y_val: np.ndarray, p_val: np.ndarray) -> float:
    """Select validation-F1 threshold rejecting single-class collapse, falling back to 0.50."""
    best_th = 0.50
    best_f1 = -1.0
    found_valid = False
    for th in np.linspace(0.05, 0.95, 91):
        preds = (p_val >= th).astype(np.int64)
        if np.unique(preds).size < 2:
            continue
        score = float(f1_score(y_val, preds, zero_division=0))
        if (score > best_f1 + 1e-12) or (
            abs(score - best_f1) <= 1e-12 and abs(th - 0.50) < abs(best_th - 0.50)
        ):
            best_f1 = score
            best_th = float(th)
            found_valid = True
    return best_th if found_valid else 0.50


def run_finer_grid_ablation(cfg: SupplementsConfig) -> tuple[list[dict[str, object]], list[dict[str, object]]]:
    """Compare [1,2,4,8] (x94) vs [1,2,4,8,16] (x353) on KolektorSDD2 across seeds 42..44."""
    x_tr_img, y_tr, x_te_img, y_te = _load_kolektor_images(cfg.kolektor_preprocessed_dir)
    logger.info(
        "Loaded KolektorSDD2 images: train=%d (%d defect), test=%d (%d defect)",
        len(y_tr),
        int(y_tr.sum()),
        len(y_te),
        int(y_te.sum()),
    )

    grid_specs = (
        ("x94_g8", cfg.base_grid_levels, cfg.base_asym_scales),
        ("x353_g16", cfg.fine_grid_levels, cfg.fine_asym_scales),
    )

    per_run_rows: list[dict[str, object]] = []
    for desc_name, g_levels, a_scales in grid_specs:
        t0 = time.perf_counter()
        _, _, x_tr_feat = _extract_descriptor(x_tr_img, g_levels, a_scales, cfg.bins)
        _, _, x_te_feat = _extract_descriptor(x_te_img, g_levels, a_scales, cfg.bins)
        ext_ms = (time.perf_counter() - t0) * 1000.0 / (len(y_tr) + len(y_te))
        n_features = int(x_tr_feat.shape[1])
        g_max = max(g_levels)
        # Analytical Q15 SRAM footprint for streaming row-band + coarse histograms + descriptor vector
        # Streaming band holds g_max finest cells (uint16_t * bins) + coarse pyramid cells (uint32_t * bins)
        n_coarse_cells = sum(g * g for g in g_levels if g < g_max)
        stream_sram_bytes = g_max * cfg.bins * 2 + n_coarse_cells * cfg.bins * 4 + n_features * 2
        batch_sram_bytes = (g_max * g_max) * cfg.bins * 2 + n_coarse_cells * cfg.bins * 4 + n_features * 2

        for seed in cfg.seeds:
            sss = StratifiedShuffleSplit(n_splits=1, test_size=cfg.val_ratio, random_state=seed)
            idx_sub, idx_val = next(sss.split(x_tr_feat, y_tr))

            for regime, tr_idx, val_idx in (
                ("ml_100", np.arange(len(y_tr)), None),
                ("ml_85", idx_sub, idx_val),
            ):
                for clf_name in ("lr_dot", "mlp_16_dot"):
                    if clf_name == "lr_dot":
                        clf = LinearDotCoreClassifier(
                            C=cfg.lr_C,
                            solver=cfg.lr_solver,
                            max_iter=cfg.lr_max_iter,
                            class_weight="balanced",
                            random_state=seed,
                        )
                        n_params = n_features + 1
                    else:
                        clf = MlpDotCoreClassifier(
                            hidden_dims=(cfg.mlp_hidden_dim,),
                            epochs=cfg.mlp_epochs,
                            learning_rate=cfg.mlp_learning_rate,
                            weight_decay=cfg.mlp_weight_decay,
                            dropout=cfg.mlp_dropout,
                            positive_weight_mode="balanced",
                            train_threads=cfg.mlp_train_threads,
                            random_state=seed,
                        )
                        n_params = (n_features + 1) * cfg.mlp_hidden_dim + cfg.mlp_hidden_dim + 1

                    clf.fit(x_tr_feat[tr_idx], y_tr[tr_idx])
                    p_test = clf.predict_proba(x_te_feat)[:, 1]
                    roc = float(roc_auc_score(y_te, p_test))
                    pr = float(average_precision_score(y_te, p_test))

                    pred_05 = (p_test >= 0.50).astype(np.int64)
                    f1_05 = float(f1_score(y_te, pred_05, zero_division=0))
                    bal_05 = float(balanced_accuracy_score(y_te, pred_05))

                    if val_idx is not None:
                        p_val = clf.predict_proba(x_tr_feat[val_idx])[:, 1]
                        th_grd = _calibrate_guarded_threshold(y_tr[val_idx], p_val)
                        pred_grd = (p_test >= th_grd).astype(np.int64)
                        f1_grd = float(f1_score(y_te, pred_grd, zero_division=0))
                        bal_grd = float(balanced_accuracy_score(y_te, pred_grd))
                    else:
                        th_grd = 0.50
                        f1_grd = f1_05
                        bal_grd = bal_05

                    per_run_rows.append(
                        {
                            "descriptor": desc_name,
                            "grid_levels": str(list(g_levels)),
                            "cell_px": cfg.image_size // g_max,
                            "n_features": n_features,
                            "stream_sram_bytes": stream_sram_bytes,
                            "batch_sram_bytes": batch_sram_bytes,
                            "py_extract_ms_per_img": round(ext_ms, 4),
                            "classifier": clf_name,
                            "n_params": n_params,
                            "split_regime": regime,
                            "seed": seed,
                            "roc_auc": round(roc, cfg.float_precision),
                            "pr_auc": round(pr, cfg.float_precision),
                            "f1_fixed_05": round(f1_05, cfg.float_precision),
                            "bal_acc_fixed_05": round(bal_05, cfg.float_precision),
                            "th_guarded": round(th_grd, 4),
                            "f1_guarded": round(f1_grd, cfg.float_precision),
                            "bal_acc_guarded": round(bal_grd, cfg.float_precision),
                        }
                    )

    # Aggregate mean +/- sd across seeds
    summary_rows: list[dict[str, object]] = []
    keys_seen: list[tuple[str, str, str]] = []
    for r in per_run_rows:
        k = (str(r["descriptor"]), str(r["classifier"]), str(r["split_regime"]))
        if k not in keys_seen:
            keys_seen.append(k)

    for desc_name, clf_name, regime in keys_seen:
        grp = [
            r
            for r in per_run_rows
            if r["descriptor"] == desc_name
            and r["classifier"] == clf_name
            and r["split_regime"] == regime
        ]
        ref = grp[0]
        def _ms(col: str) -> tuple[float, float]:
            vals = [float(x[col]) for x in grp]
            m = statistics.mean(vals)
            s = statistics.stdev(vals) if len(vals) > 1 else 0.0
            return round(m, cfg.float_precision), round(s, cfg.float_precision)

        roc_m, roc_s = _ms("roc_auc")
        pr_m, pr_s = _ms("pr_auc")
        f05_m, f05_s = _ms("f1_fixed_05")
        fgrd_m, fgrd_s = _ms("f1_guarded")
        bal_m, bal_s = _ms("bal_acc_guarded")
        summary_rows.append(
            {
                "descriptor": desc_name,
                "cell_px": ref["cell_px"],
                "n_features": ref["n_features"],
                "n_params": ref["n_params"],
                "stream_sram_bytes": ref["stream_sram_bytes"],
                "batch_sram_bytes": ref["batch_sram_bytes"],
                "classifier": clf_name,
                "split_regime": regime,
                "n_seeds": len(grp),
                "roc_auc_mean": roc_m,
                "roc_auc_sd": roc_s,
                "pr_auc_mean": pr_m,
                "pr_auc_sd": pr_s,
                "f1_fixed_05_mean": f05_m,
                "f1_fixed_05_sd": f05_s,
                "f1_guarded_mean": fgrd_m,
                "f1_guarded_sd": fgrd_s,
                "bal_acc_guarded_mean": bal_m,
                "bal_acc_guarded_sd": bal_s,
            }
        )

    return per_run_rows, summary_rows


def _write_csv(path: Path, rows: Sequence[Mapping[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        return
    fieldnames = list(rows[0].keys())
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m experiments.evaluate_rigor_supplements",
        description="Run empirical Proposition 1 (D2/C4/Z2) verification and 16x16 grid ablation.",
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("configs/rigor/supplements.toml"),
        help="Path to TOML configuration.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    configure_logging()
    args = build_parser().parse_args(argv)
    try:
        cfg = load_supplements_config(args.config, PROJECT_ROOT)
        cfg.results_dir.mkdir(parents=True, exist_ok=True)

        sym_res = run_proposition1_empirical_check(cfg)
        sym_path = cfg.results_dir / "proposition1_symmetry_check.json"
        sym_path.write_text(json.dumps(sym_res, indent=2), encoding="utf-8")

        per_run, summary = run_finer_grid_ablation(cfg)
        _write_csv(cfg.results_dir / "finer_grid_ksdd2_runs.csv", per_run)
        _write_csv(cfg.results_dir / "finer_grid_ksdd2_summary.csv", summary)

        logger.info("Saved supplemental rigor results under %s", cfg.results_dir)
        return 0
    except (OSError, ValueError, KeyError) as exc:
        logger.error("Supplemental rigor run failed: %s", exc)
        raise SystemExit(f"error: {exc}") from exc


if __name__ == "__main__":
    raise SystemExit(main())
