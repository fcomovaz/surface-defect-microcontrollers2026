"""Phase 6A: Asymmetric per-tensor INT8 activation + per-channel symmetric INT8 weight PTQ
control (TFLM standard) compared against FP32 and symmetric INT8 PTQ on KolektorSDD2
and MVTec AD (3 seeds: 42, 43, 44) across the 10-model MCU CNN frontier.

Usage (PowerShell from repository `code/` directory):
    .\\.venv\\Scripts\\python.exe -m experiments.eval_asymmetric_ptq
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

import numpy as np
import torch
from torch import nn

from configs.logging import configure_logging, logger
from experiments.eval_perchannel_and_resnet import (
    SPECS,
    _build_model,
    _downsample_partition,
    _evaluate_int8_ptq_per_channel,
    _fold_all_bn,
    _sym_int8_per_channel_weight,
)
from src.models.cnn.architectures.common import seed_everything, select_device
from src.models.cnn.data import CnnDatasetPartition, load_cnn_partition
from src.models.rigor_cnn import (
    build_base_cnn_config,
    evaluate_model_rigor,
    evaluate_probabilities,
    load_rigor_cnn_config,
    train_rigor_model,
)


def _asym_int8_fake_quant(t: torch.Tensor, scale: float, zero_point: int) -> torch.Tensor:
    """Asymmetric affine INT8 fake quantization matching TFLM (q in [-128, 127])."""
    if scale <= 0.0:
        return t
    q = torch.clamp(torch.round(t / scale) + float(zero_point), -128.0, 127.0)
    return (q - float(zero_point)) * scale


def _calc_asym_qparams(vmin: float, vmax: float) -> tuple[float, int]:
    """Compute affine INT8 (scale, zero_point) covering [min(0, vmin), max(0, vmax)]."""
    lo = min(0.0, float(vmin))
    hi = max(0.0, float(vmax))
    if hi <= lo:
        return 1.0, 0
    scale = (hi - lo) / 255.0
    zp = int(round(-128.0 - lo / scale))
    zp = max(-128, min(127, zp))
    return scale, zp


@torch.no_grad()
def evaluate_int8_ptq_asymmetric(
    model: nn.Module,
    part: CnnDatasetPartition,
    device: torch.device,
    policy: Any,
    batch_size: int = 32,
) -> Any:
    """TFLM-standard per-channel symmetric INT8 weights + asymmetric per-tensor INT8 activations.

    Post-ReLU activations span [0, vmax] and therefore map to the full 256-level [-128, 127]
    range (zero_point = -128) instead of discarding half the dynamic range as in symmetric PTQ.
    Calibration is strictly restricted to X_train, and tau* is recalibrated strictly on val.
    """
    q_model = _fold_all_bn(model).to(device).eval()

    # 1. Per-channel symmetric INT8 weights ([-127, 127] along out_channels axis 0)
    for mod in q_model.modules():
        if isinstance(mod, (nn.Conv2d, nn.Linear)):
            mod.weight.data.copy_(_sym_int8_per_channel_weight(mod.weight.data))

    # 2. Calibrate input & layer activation [min, max] STRICTLY on X_train
    x_tr = part.X_train
    in_min = float(x_tr.min().item())
    in_max = float(x_tr.max().item())
    in_scale, in_zp = _calc_asym_qparams(in_min, in_max)

    act_min: dict[str, float] = {}
    act_max: dict[str, float] = {}
    hooks = []

    def _make_cal_hook(name: str):
        def _hook(_mod: nn.Module, _inp: Any, out: torch.Tensor) -> None:
            o = out.detach()
            lo = float(o.min().item())
            hi = float(o.max().item())
            if name not in act_min or lo < act_min[name]:
                act_min[name] = lo
            if name not in act_max or hi > act_max[name]:
                act_max[name] = hi

        return _hook

    target_layers: list[tuple[str, nn.Module]] = []
    for name, mod in q_model.named_modules():
        if isinstance(mod, (nn.Conv2d, nn.ReLU, nn.AdaptiveAvgPool2d)):
            target_layers.append((name, mod))
            hooks.append(mod.register_forward_hook(_make_cal_hook(name)))

    for i in range(0, len(x_tr), batch_size):
        xb = _asym_int8_fake_quant(x_tr[i : i + batch_size].to(device), in_scale, in_zp)
        _ = q_model(xb)

    for h in hooks:
        h.remove()

    # 3. Register asymmetric INT8 activation quantizer hooks for val/test
    q_hooks = []

    def _make_q_hook(scale: float, zp: int):
        def _hook(_mod: nn.Module, _inp: Any, out: torch.Tensor) -> torch.Tensor:
            return _asym_int8_fake_quant(out, scale, zp)

        return _hook

    for name, mod in target_layers:
        if name in act_min and name in act_max:
            sc, zp = _calc_asym_qparams(act_min[name], act_max[name])
            q_hooks.append(mod.register_forward_hook(_make_q_hook(sc, zp)))

    def _predict_probs(x: torch.Tensor) -> np.ndarray:
        probs: list[np.ndarray] = []
        for i in range(0, len(x), batch_size):
            xb = _asym_int8_fake_quant(x[i : i + batch_size].to(device), in_scale, in_zp)
            logits = q_model(xb)
            p = torch.softmax(logits, dim=1)[:, 1].cpu().numpy()
            probs.append(p)
        return np.concatenate(probs, axis=0)

    p_va = _predict_probs(part.X_val)
    p_te = _predict_probs(part.X_test)

    for h in q_hooks:
        h.remove()

    return evaluate_probabilities(
        y_val=part.y_val.numpy(),
        y_prob_val=p_va,
        y_test=part.y_test.numpy(),
        y_prob_test=p_te,
        policy=policy,
        inference_elapsed_s=0.0,
    )


def _write_csv(path: Path, rows: Sequence[Mapping[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        return
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Phase 6A: Asymmetric INT8 activation PTQ control.")
    p.add_argument(
        "--config",
        type=Path,
        default=PROJECT_ROOT / "configs" / "rigor" / "cnn_controls.toml",
    )
    p.add_argument(
        "--out-csv",
        type=Path,
        default=PROJECT_ROOT / "results" / "rigor" / "q2_controls" / "p6_asymmetric_ptq_frontier.csv",
    )
    p.add_argument(
        "--datasets",
        nargs="+",
        default=["kolektorsdd2", "mvtec-ad"],
        choices=["kolektorsdd2", "mvtec-ad"],
    )
    return p


def main(argv: list[str] | None = None) -> int:
    configure_logging()
    args = build_parser().parse_args(argv)
    try:
        device = select_device("cuda")
        logger.info("Phase 6A running on device: %s", device)
        rigor_cfg = load_rigor_cnn_config(args.config, PROJECT_ROOT)
        seeds = (42, 43, 44)

        mv_base = build_base_cnn_config(rigor_cfg, "mvtecad", inverted=False, pretrained=False)
        kol_base = build_base_cnn_config(rigor_cfg, "kolektorsdd2", inverted=False, pretrained=False)
        categories = tuple(mv_base.subdatasets)

        mv_tuned = replace(mv_base, training=replace(mv_base.training, batch_size=16, early_stopping_patience=10))
        kol_tuned = replace(kol_base, training=replace(kol_base.training, batch_size=16, early_stopping_patience=10))

        cache: dict[tuple[str, str, int], CnnDatasetPartition] = {}
        t_load = time.perf_counter()
        for seed in seeds:
            if "kolektorsdd2" in args.datasets:
                cache[("kolektorsdd2", "full", seed)] = load_cnn_partition(kol_tuned, object_name=None, seed=seed)
            if "mvtec-ad" in args.datasets:
                for cat in categories:
                    cache[("mvtec-ad", cat, seed)] = load_cnn_partition(mv_tuned, object_name=cat, seed=seed)
        logger.info("Pre-loaded %d partitions in %.1fs", len(cache), time.perf_counter() - t_load)

        ds_plan = []
        if "kolektorsdd2" in args.datasets:
            ds_plan.append(("kolektorsdd2", kol_tuned, ("full",)))
        if "mvtec-ad" in args.datasets:
            ds_plan.append(("mvtec-ad", mv_tuned, categories))

        rows: list[dict[str, Any]] = []
        t0 = time.perf_counter()
        for spec in SPECS:
            t_spec = time.perf_counter()
            n_params = sum(p.numel() for p in _build_model(spec).parameters())
            for ds_name, cfg_t, objs in ds_plan:
                for cat in objs:
                    for seed in seeds:
                        seed_everything(seed)
                        part = _downsample_partition(cache[(ds_name, cat, seed)], spec.img_size)
                        model = _build_model(spec)
                        train_rigor_model(model, part, cfg_t, seed=seed, device=device)

                        rec_fp32, _, _ = evaluate_model_rigor(
                            model, part, device=device, batch_size=32, policy=rigor_cfg.thresholds
                        )
                        rec_sym = _evaluate_int8_ptq_per_channel(
                            model, part, device=device, policy=rigor_cfg.thresholds, batch_size=32
                        )
                        rec_asym = evaluate_int8_ptq_asymmetric(
                            model, part, device=device, policy=rigor_cfg.thresholds, batch_size=32
                        )
                        rows.append(
                            {
                                "dataset": ds_name,
                                "category": cat,
                                "model": spec.tag,
                                "arch": spec.arch,
                                "img_size": spec.img_size,
                                "params": n_params,
                                "int8_arena_fused_bytes": spec.int8_arena_fused_bytes,
                                "seed": seed,
                                "fp32_roc_auc": round(rec_fp32.roc_auc, 6),
                                "fp32_pr_auc": round(rec_fp32.pr_auc, 6),
                                "fp32_f1_guarded": round(rec_fp32.val_f1_guarded.f1, 6),
                                "fp32_collapsed": int(rec_fp32.val_f1_guarded.test_collapsed),
                                "sym_roc_auc": round(rec_sym.roc_auc, 6),
                                "sym_pr_auc": round(rec_sym.pr_auc, 6),
                                "sym_f1_guarded": round(rec_sym.val_f1_guarded.f1, 6),
                                "sym_collapsed": int(rec_sym.val_f1_guarded.test_collapsed),
                                "asym_roc_auc": round(rec_asym.roc_auc, 6),
                                "asym_pr_auc": round(rec_asym.pr_auc, 6),
                                "asym_f1_guarded": round(rec_asym.val_f1_guarded.f1, 6),
                                "asym_collapsed": int(rec_asym.val_f1_guarded.test_collapsed),
                            }
                        )
            _write_csv(args.out_csv, rows)
            logger.info(
                "  Completed %s (params=%d) in %.1fs",
                spec.tag,
                n_params,
                time.perf_counter() - t_spec,
            )

        logger.info("Phase 6A finished in %.1fs (rows=%d)", time.perf_counter() - t0, len(rows))
        return 0
    except (OSError, ValueError, RuntimeError) as exc:
        logger.error("Phase 6A failed: %s", exc)
        raise SystemExit(f"error: {exc}") from exc


if __name__ == "__main__":
    raise SystemExit(main())
