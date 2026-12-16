"""Round-2 Q2 GPU controls: tuned batch-16 scratch CNNs on KolektorSDD2 (3 seeds 42-44).

Provides symmetric coverage of batch-16 tuned CNNs (`ultra_tiny_b16`, `tiny_resnet_b16`,
`small_cnn_b16`) on KolektorSDD2 alongside MVTec AD.

Usage:
    .\.venv\Scripts\python.exe -m experiments.eval_round2_gpu
"""

from __future__ import annotations

import argparse
import csv
from dataclasses import replace
from pathlib import Path
import sys
import time
from typing import Any, Mapping, Sequence

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from configs.logging import configure_logging, logger
from src.models.cnn.architectures import create_model
from src.models.cnn.architectures.common import seed_everything, select_device
from src.models.cnn.data import load_cnn_partition
from src.models.rigor_cnn import (
    RigorCnnConfig,
    build_base_cnn_config,
    evaluate_model_rigor,
    load_rigor_cnn_config,
    train_rigor_model,
)


def _write_csv(path: Path, rows: Sequence[Mapping[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        return
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


def run_ksdd2_b16(rigor_cfg: RigorCnnConfig, out_dir: Path) -> None:
    device = select_device("cuda")
    t0 = time.perf_counter()
    seeds = (42, 43, 44)
    kol_base = build_base_cnn_config(rigor_cfg, "kolektorsdd2", inverted=False, pretrained=False)
    kol_b16 = replace(
        kol_base,
        training=replace(kol_base.training, batch_size=16, early_stopping_patience=10),
    )

    rows: list[dict[str, Any]] = []
    for arch in ("ultra_tiny", "tiny_resnet", "small_cnn"):
        t_m = time.perf_counter()
        for seed in seeds:
            seed_everything(seed)
            part = load_cnn_partition(kol_b16, object_name=None, seed=seed)
            model = create_model(arch, num_classes=2)
            train_rigor_model(model, part, kol_b16, seed=seed, device=device)
            rec, _, _ = evaluate_model_rigor(
                model, part, device=device, batch_size=32, policy=rigor_cfg.thresholds
            )
            rows.append(
                {
                    "dataset": "kolektorsdd2",
                    "category": "full",
                    "model": f"{arch}_b16",
                    "seed": seed,
                    "roc_auc": round(rec.roc_auc, 6),
                    "pr_auc": round(rec.pr_auc, 6),
                    "f1_fixed_05": round(rec.fixed_05.f1, 6),
                    "f1_guarded": round(rec.val_f1_guarded.f1, 6),
                    "collapsed_fixed_05": int(rec.fixed_05.test_collapsed),
                    "collapsed_guarded": int(rec.val_f1_guarded.test_collapsed),
                }
            )
        _write_csv(out_dir / "r4_ksdd2_cnn_b16.csv", rows)
        logger.info("Finished %s_b16 on KSDD2 in %.1fs", arch, time.perf_counter() - t_m)
    logger.info("Finished ALL KSDD2 batch-16 CNN controls in %.1fs", time.perf_counter() - t0)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run Round-2 KSDD2 batch-16 GPU CNN controls.")
    parser.add_argument("--config", type=Path, default=Path("configs/rigor/cnn_controls.toml"))
    parser.add_argument("--output-dir", type=Path, default=Path("results/rigor/q2_controls"))
    args = parser.parse_args(argv)
    configure_logging()
    rigor_cfg = load_rigor_cnn_config(args.config, PROJECT_ROOT)
    out_dir = args.output_dir if args.output_dir.is_absolute() else (PROJECT_ROOT / args.output_dir).resolve()
    run_ksdd2_b16(rigor_cfg, out_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
