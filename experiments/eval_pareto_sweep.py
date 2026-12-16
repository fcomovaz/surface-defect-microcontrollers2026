"""Phase 1a GPU experiments: CNN Pareto sweep (FP32 + train-calibrated INT8 PTQ),
zero-shot test-only polarity canonicalization, and 15-category MVTec AD extraction.

Pre-registered decision rule (fixed before running):
  - x94 is operationally preferable when its ROC-AUC is within 0.02 of a deployable
    MCU CNN while achieving >= 5x lower compute latency (or whenever the CNN exceeds
    usable board SRAM).
  - Tuned CNN hyperparameters (batch_size=16, early_stopping_patience=10) were chosen
    after observing small-sample collapse under batch_size=64.
  - Symmetric per-tensor INT8 PTQ scales are calibrated strictly on X_train.

Usage (PowerShell from repository `code/` directory):
    .\\.venv\\Scripts\\python.exe -m experiments.eval_pareto_sweep
"""

from __future__ import annotations

import argparse
import copy
import csv
from dataclasses import dataclass, replace
from pathlib import Path
import sys
import time
from typing import Any, Mapping, Sequence

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
import pandas as pd
import torch
from torch import nn
import torch.nn.functional as F

from configs.logging import configure_logging, logger
from src.models.cnn.architectures import create_model
from src.models.cnn.architectures.common import seed_everything, select_device
from src.models.cnn.architectures.ds_cnn import DepthwiseSeparableConv
from src.models.cnn.data import CnnDatasetPartition, load_cnn_partition
from src.models.rigor_cnn import (
    RigorCnnConfig,
    build_base_cnn_config,
    evaluate_model_rigor,
    evaluate_probabilities,
    load_rigor_cnn_config,
    train_rigor_model,
)


class UltraTinyWideCNN(nn.Module):
    """Width-scaled UltraTinyCNN with channels [8*w, 16*w, 32*w].

    Receives grayscale images [B, 1, H, W] and outputs logits [B, num_classes].
    """

    def __init__(self, width_mult: int = 2, num_classes: int = 2) -> None:
        super().__init__()
        c1, c2, c3 = 8 * width_mult, 16 * width_mult, 32 * width_mult
        self.stem = nn.Sequential(
            nn.Conv2d(1, c1, 3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(c1),
            nn.ReLU(),
        )
        self.block1 = DepthwiseSeparableConv(c1, c2, stride=2)
        self.block2 = DepthwiseSeparableConv(c2, c3, stride=2)
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.classifier = nn.Linear(c3, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.stem(x)
        x = self.block1(x)
        x = self.block2(x)
        x = self.pool(x)
        return self.classifier(torch.flatten(x, 1))


@dataclass(frozen=True, slots=True)
class SweepSpec:
    tag: str
    arch: str
    width_mult: int
    img_size: int
    q15_arena_oop_bytes: int
    int8_arena_oop_bytes: int
    int8_arena_fused_bytes: int


SWEEP_SPECS: tuple[SweepSpec, ...] = (
    # UltraTiny w=1 ([8,16,32], 1154 params):
    #   oop elements = H*W*(1 + 2 + 2) = 5*H*W; fused elements = H*W*(1 + 2) = 3*H*W
    SweepSpec("ultra_tiny_32x32", "ultra_tiny", 1, 32, 10 * 32 * 32, 5 * 32 * 32, 3 * 32 * 32),
    SweepSpec("ultra_tiny_48x48", "ultra_tiny", 1, 48, 10 * 48 * 48, 5 * 48 * 48, 3 * 48 * 48),
    # UltraTiny w=2 ([16,32,64], 3890 params):
    #   oop elements = H*W*(1 + 4 + 4) = 9*H*W; fused elements = H*W*(1 + 4) = 5*H*W
    SweepSpec("ultra_tiny_48x48_w2", "ultra_tiny_w2", 2, 48, 18 * 48 * 48, 9 * 48 * 48, 5 * 48 * 48),
    SweepSpec("ultra_tiny_64x64", "ultra_tiny", 1, 64, 10 * 64 * 64, 5 * 64 * 64, 3 * 64 * 64),
    SweepSpec("ultra_tiny_64x64_w2", "ultra_tiny_w2", 2, 64, 18 * 64 * 64, 9 * 64 * 64, 5 * 64 * 64),
    SweepSpec("ultra_tiny_96x96", "ultra_tiny", 1, 96, 10 * 96 * 96, 5 * 96 * 96, 3 * 96 * 96),
    SweepSpec("ultra_tiny_128x128", "ultra_tiny", 1, 128, 10 * 128 * 128, 5 * 128 * 128, 3 * 128 * 128),
    # Tiny-ResNet at 64x64: stem [16,32,32]=16384 els, block1 residual+conv1+conv2 = 3*16384 = 49152 els
    #   Q15 fused ~ 98304 B (~96 KB), oop ~ 104448 B (~102 KB); INT8 fused ~ 49152 B (48 KB)
    SweepSpec("tiny_resnet_64x64", "tiny_resnet", 1, 64, 104448, 52224, 49152),
)


def _build_model(spec: SweepSpec) -> nn.Module:
    if spec.arch == "ultra_tiny":
        return create_model("ultra_tiny", num_classes=2)
    if spec.arch == "ultra_tiny_w2":
        return UltraTinyWideCNN(width_mult=spec.width_mult, num_classes=2)
    if spec.arch == "tiny_resnet":
        return create_model("tiny_resnet", num_classes=2)
    raise ValueError(f"Unknown arch: {spec.arch}")


def _downsample_partition(part: CnnDatasetPartition, size: int) -> CnnDatasetPartition:
    if size == part.X_train.shape[-1]:
        return part

    def _rs(t: torch.Tensor) -> torch.Tensor:
        if t.shape[0] == 0:
            return t
        return F.interpolate(t, size=(size, size), mode="area")

    return replace(
        part,
        X_train=_rs(part.X_train),
        X_val=_rs(part.X_val),
        X_test=_rs(part.X_test),
    )


def _fold_conv_bn(conv: nn.Conv2d, bn: nn.BatchNorm2d) -> nn.Conv2d:
    """Algebraically fold BatchNorm2d into Conv2d in eval mode."""
    fused = nn.Conv2d(
        conv.in_channels,
        conv.out_channels,
        conv.kernel_size,
        stride=conv.stride,
        padding=conv.padding,
        dilation=conv.dilation,
        groups=conv.groups,
        bias=True,
    ).to(conv.weight.device)

    w = conv.weight.detach()
    b = (
        conv.bias.detach()
        if conv.bias is not None
        else torch.zeros(conv.out_channels, device=w.device, dtype=w.dtype)
    )
    gamma = bn.weight.detach()
    beta = bn.bias.detach()
    mean = bn.running_mean.detach()
    var = bn.running_var.detach()
    inv_std = torch.rsqrt(var + bn.eps)
    scale = gamma * inv_std

    fused.weight.data.copy_(w * scale.view(-1, 1, 1, 1))
    fused.bias.data.copy_((b - mean) * scale + beta)
    return fused


def _fold_all_bn(model: nn.Module) -> nn.Module:
    """Return a deep copy of model with all Conv2d+BatchNorm2d pairs folded."""
    m = copy.deepcopy(model).eval()

    # Fold nn.Sequential(Conv2d, BatchNorm2d, ...)
    for module in m.modules():
        if isinstance(module, nn.Sequential):
            for i in range(len(module) - 1):
                if isinstance(module[i], nn.Conv2d) and isinstance(module[i + 1], nn.BatchNorm2d):
                    module[i] = _fold_conv_bn(module[i], module[i + 1])
                    module[i + 1] = nn.Identity()
        elif isinstance(module, DepthwiseSeparableConv):
            module.depthwise = _fold_conv_bn(module.depthwise, module.depthwise_bn)
            module.depthwise_bn = nn.Identity()
            module.pointwise = _fold_conv_bn(module.pointwise, module.pointwise_bn)
            module.pointwise_bn = nn.Identity()
        elif hasattr(module, "conv1") and hasattr(module, "bn1") and isinstance(module.bn1, nn.BatchNorm2d):
            module.conv1 = _fold_conv_bn(module.conv1, module.bn1)
            module.bn1 = nn.Identity()
            module.conv2 = _fold_conv_bn(module.conv2, module.bn2)
            module.bn2 = nn.Identity()
    return m


def _sym_int8_fake_quant(t: torch.Tensor, scale: float) -> torch.Tensor:
    if scale <= 0.0:
        return t
    return torch.clamp(torch.round(t / scale), -127.0, 127.0) * scale


@torch.no_grad()
def _evaluate_int8_ptq(
    model: nn.Module,
    part: CnnDatasetPartition,
    device: torch.device,
    policy: Any,
    batch_size: int = 32,
) -> Any:
    """Train-only calibrated symmetric per-tensor INT8 PTQ evaluation."""
    q_model = _fold_all_bn(model).to(device).eval()

    # 1. Quantize Conv2d & Linear weights symmetrically per-tensor ([-127, 127])
    for mod in q_model.modules():
        if isinstance(mod, (nn.Conv2d, nn.Linear)):
            w_max = float(mod.weight.detach().abs().max().item())
            if w_max > 0.0:
                s_w = w_max / 127.0
                mod.weight.data.copy_(_sym_int8_fake_quant(mod.weight.data, s_w))

    # 2. Calibrate input & layer output activation scales STRICTLY on X_train
    x_tr = part.X_train
    in_max = float(x_tr.abs().max().item())
    in_scale = in_max / 127.0 if in_max > 0.0 else 1.0

    act_max: dict[str, float] = {}
    hooks = []

    def _make_cal_hook(name: str):
        def _hook(_mod: nn.Module, _inp: Any, out: torch.Tensor) -> None:
            v = float(out.detach().abs().max().item())
            if v > act_max.get(name, 0.0):
                act_max[name] = v

        return _hook

    target_layers: list[tuple[str, nn.Module]] = []
    for name, mod in q_model.named_modules():
        if isinstance(mod, (nn.Conv2d, nn.ReLU, nn.AdaptiveAvgPool2d)):
            target_layers.append((name, mod))
            hooks.append(mod.register_forward_hook(_make_cal_hook(name)))

    for i in range(0, len(x_tr), batch_size):
        xb = _sym_int8_fake_quant(x_tr[i : i + batch_size].to(device), in_scale)
        _ = q_model(xb)

    for h in hooks:
        h.remove()

    # 3. Register symmetric INT8 activation quantizer hooks for val/test inference
    q_hooks = []

    def _make_q_hook(scale: float):
        def _hook(_mod: nn.Module, _inp: Any, out: torch.Tensor) -> torch.Tensor:
            return _sym_int8_fake_quant(out, scale)

        return _hook

    for name, mod in target_layers:
        s = act_max.get(name, 0.0) / 127.0
        if s > 0.0:
            q_hooks.append(mod.register_forward_hook(_make_q_hook(s)))

    def _predict_probs(x: torch.Tensor) -> np.ndarray:
        probs: list[np.ndarray] = []
        for i in range(0, len(x), batch_size):
            xb = _sym_int8_fake_quant(x[i : i + batch_size].to(device), in_scale)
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


def _run_stage1_sweep(
    rigor_cfg: RigorCnnConfig,
    kol_cfg: Any,
    mv_cfg: Any,
    categories: tuple[str, ...],
    seeds: tuple[int, ...],
    device: torch.device,
    out_csv: Path,
) -> list[dict[str, Any]]:
    logger.info("Stage 1/3: 8-point CNN Pareto sweep (FP32 + train-calibrated INT8 PTQ)...")
    t0 = time.perf_counter()
    rows: list[dict[str, Any]] = []

    for spec in SWEEP_SPECS:
        t_spec = time.perf_counter()
        n_params = sum(p.numel() for p in _build_model(spec).parameters())
        for ds_name, cfg_t, objs in (
            ("kolektorsdd2", kol_cfg, (None,)),
            ("mvtec-ad", mv_cfg, categories),
        ):
            for obj in objs:
                for seed in seeds:
                    seed_everything(seed)
                    part = _downsample_partition(
                        load_cnn_partition(cfg_t, object_name=obj, seed=seed), spec.img_size
                    )
                    model = _build_model(spec)
                    train_rigor_model(model, part, cfg_t, seed=seed, device=device)

                    rec_fp32, _, _ = evaluate_model_rigor(
                        model, part, device=device, batch_size=32, policy=rigor_cfg.thresholds
                    )
                    rec_int8 = _evaluate_int8_ptq(
                        model, part, device=device, policy=rigor_cfg.thresholds, batch_size=32
                    )

                    rows.append(
                        {
                            "dataset": ds_name,
                            "category": "full" if obj is None else obj,
                            "model": spec.tag,
                            "arch": spec.arch,
                            "width_mult": spec.width_mult,
                            "img_size": spec.img_size,
                            "params": n_params,
                            "q15_arena_oop_bytes": spec.q15_arena_oop_bytes,
                            "int8_arena_oop_bytes": spec.int8_arena_oop_bytes,
                            "int8_arena_fused_bytes": spec.int8_arena_fused_bytes,
                            "seed": seed,
                            "fp32_roc_auc": round(rec_fp32.roc_auc, 6),
                            "fp32_pr_auc": round(rec_fp32.pr_auc, 6),
                            "fp32_f1_guarded": round(rec_fp32.val_f1_guarded.f1, 6),
                            "fp32_collapsed": int(rec_fp32.val_f1_guarded.test_collapsed),
                            "int8_roc_auc": round(rec_int8.roc_auc, 6),
                            "int8_pr_auc": round(rec_int8.pr_auc, 6),
                            "int8_f1_guarded": round(rec_int8.val_f1_guarded.f1, 6),
                            "int8_collapsed": int(rec_int8.val_f1_guarded.test_collapsed),
                        }
                    )
        _write_csv(out_csv, rows)
        logger.info(
            "  Completed %s (params=%d, q15=%d B, int8_fused=%d B) in %.1fs",
            spec.tag,
            n_params,
            spec.q15_arena_oop_bytes,
            spec.int8_arena_fused_bytes,
            time.perf_counter() - t_spec,
        )

    logger.info("Stage 1 finished in %.1fs (rows=%d)", time.perf_counter() - t0, len(rows))
    return rows


def _canonicalize_test_tensor(
    x_norm: torch.Tensor,
    norm_mean: float,
    norm_std: float,
    is_ksdd2: bool,
    mode: str,
    train_roi_mean_01: float,
) -> torch.Tensor:
    """Zero-shot test-only polarity canonicalization in [0,1] pixel space.

    For KolektorSDD2, restricts mean computation and flipping strictly to non-zero
    content columns (excluding black letterbox padding).
    """
    x01 = torch.clamp(x_norm * norm_std + norm_mean, 0.0, 1.0)
    out = x01.clone()
    for i in range(out.shape[0]):
        img = out[i, 0]  # [H, W]
        if is_ksdd2:
            col_mask = img.max(dim=0).values > 1e-4
            if not bool(col_mask.any()):
                continue
            roi = img[:, col_mask]
            mu = float(roi.mean().item())
            if mode == "canon_roi_127":
                do_flip = mu > 0.5
            elif mode == "canon_roi_train_anchor":
                do_flip = abs((1.0 - mu) - train_roi_mean_01) < abs(mu - train_roi_mean_01)
            else:
                raise ValueError(mode)
            if do_flip:
                img[:, col_mask] = 1.0 - roi
        else:
            mu = float(img.mean().item())
            if mode == "canon_roi_127":
                do_flip = mu > 0.5
            elif mode == "canon_roi_train_anchor":
                do_flip = abs((1.0 - mu) - train_roi_mean_01) < abs(mu - train_roi_mean_01)
            else:
                raise ValueError(mode)
            if do_flip:
                out[i, 0] = 1.0 - img
    return (out - norm_mean) / norm_std


def _compute_train_roi_mean_01(
    x_norm: torch.Tensor, norm_mean: float, norm_std: float, is_ksdd2: bool
) -> float:
    x01 = torch.clamp(x_norm * norm_std + norm_mean, 0.0, 1.0)
    if not is_ksdd2:
        return float(x01.mean().item())
    means: list[float] = []
    for i in range(x01.shape[0]):
        img = x01[i, 0]
        col_mask = img.max(dim=0).values > 1e-4
        if bool(col_mask.any()):
            means.append(float(img[:, col_mask].mean().item()))
    return float(np.mean(means)) if means else 0.5


def _run_stage2_polarity_canon(
    rigor_cfg: RigorCnnConfig,
    kol_std_cfg: Any,
    kol_inv_cfg: Any,
    mv_std_cfg: Any,
    mv_inv_cfg: Any,
    categories: tuple[str, ...],
    seeds: tuple[int, ...],
    device: torch.device,
    out_csv: Path,
) -> list[dict[str, Any]]:
    logger.info("Stage 2/3: Zero-shot test-only polarity canonicalization on tuned CNNs...")
    t0 = time.perf_counter()
    rows: list[dict[str, Any]] = []

    models_cfg = (
        ("ultra_tiny_64x64", "ultra_tiny", 64),
        ("small_cnn_128x128", "small_cnn", 128),
    )

    for model_tag, arch_name, img_size in models_cfg:
        for ds_name, cfg_std, cfg_inv, objs, is_ksdd2 in (
            ("kolektorsdd2", kol_std_cfg, kol_inv_cfg, (None,), True),
            ("mvtec-ad", mv_std_cfg, mv_inv_cfg, categories, False),
        ):
            nm = cfg_std.data.normalize_mean
            ns = cfg_std.data.normalize_std
            for obj in objs:
                for seed in seeds:
                    seed_everything(seed)
                    part_std = _downsample_partition(
                        load_cnn_partition(cfg_std, object_name=obj, seed=seed), img_size
                    )
                    part_inv = _downsample_partition(
                        load_cnn_partition(cfg_inv, object_name=obj, seed=seed), img_size
                    )
                    model = create_model(arch_name, num_classes=2)
                    train_rigor_model(model, part_std, cfg_std, seed=seed, device=device)

                    # Evaluate clean, raw inverted, and 2 zero-shot test-only canonicalizations
                    train_mu = _compute_train_roi_mean_01(part_std.X_train, nm, ns, is_ksdd2)

                    eval_variants = (
                        ("clean_test", part_std.X_test),
                        ("inv_raw", part_inv.X_test),
                        (
                            "inv_canon_roi_127",
                            _canonicalize_test_tensor(
                                part_inv.X_test, nm, ns, is_ksdd2, "canon_roi_127", train_mu
                            ),
                        ),
                        (
                            "inv_canon_roi_train_anchor",
                            _canonicalize_test_tensor(
                                part_inv.X_test, nm, ns, is_ksdd2, "canon_roi_train_anchor", train_mu
                            ),
                        ),
                    )

                    for vname, x_te in eval_variants:
                        eval_part = replace(part_std, X_test=x_te)
                        rec, _, _ = evaluate_model_rigor(
                            model, eval_part, device=device, batch_size=32, policy=rigor_cfg.thresholds
                        )
                        rows.append(
                            {
                                "dataset": ds_name,
                                "category": "full" if obj is None else obj,
                                "model": model_tag,
                                "seed": seed,
                                "eval_variant": vname,
                                "roc_auc": round(rec.roc_auc, 6),
                                "f1_guarded": round(rec.val_f1_guarded.f1, 6),
                                "collapsed_guarded": int(rec.val_f1_guarded.test_collapsed),
                            }
                        )
        _write_csv(out_csv, rows)
        logger.info("  Completed polarity canon for %s (elapsed=%.1fs)", model_tag, time.perf_counter() - t0)

    logger.info("Stage 2 finished in %.1fs (rows=%d)", time.perf_counter() - t0, len(rows))
    return rows


def _run_stage3_mvtec_per_category(out_dir: Path, sweep_csv: Path) -> None:
    logger.info("Stage 3/3: Extracting 15-category MVTec AD comparison table...")
    tab_df = pd.read_csv(PROJECT_ROOT / "results" / "rigor" / "tabular" / "matched_split_per_category.csv")
    peers_df = pd.read_csv(PROJECT_ROOT / "results" / "rigor" / "peers" / "peers_matched_split_per_category.csv")
    tuned_df = pd.read_csv(out_dir / "c_cnn_tuned_runs.csv")
    sweep_df = pd.read_csv(sweep_csv)

    # Entropy94 from tabular matched_split_per_category.csv
    e_sub = tab_df[
        (tab_df["dataset"] == "mvtec-ad")
        & (tab_df["variant"] == "standard")
        & (tab_df["split_regime"] == "ml_85")
        & (tab_df["classifier"] == "mlp_16_dot")
        & (tab_df["threshold_policy"] == "val_f1_guarded")
    ]
    e_ser = e_sub.groupby("category")["roc_auc"].mean()

    # Filter x94 peers (var94, std94, sobel94): mvtec-ad, standard, ml_85, mlp_16_dot, val_f1_guarded
    p_sub = peers_df[
        (peers_df["dataset"] == "mvtec-ad")
        & (peers_df["variant"] == "standard")
        & (peers_df["split_regime"] == "ml_85")
        & (peers_df["classifier"] == "mlp_16_dot")
        & (peers_df["threshold_policy"] == "val_f1_guarded")
        & (peers_df["subset"] == "x94_full")
    ]
    p_piv = p_sub.groupby(["category", "descriptor"])["roc_auc"].mean().unstack()

    # Filter tuned CNNs: small_cnn_b16, mobilenetv3_linear_probe
    t_sub = tuned_df[tuned_df["dataset"] == "mvtec-ad"]
    t_piv = t_sub.groupby(["category", "model"])["roc_auc"].mean().unstack()

    # Filter sweep CNNs: ultra_tiny_64x64, ultra_tiny_64x64_w2, tiny_resnet_64x64
    s_sub = sweep_df[sweep_df["dataset"] == "mvtec-ad"]
    s_piv = s_sub.groupby(["category", "model"])["fp32_roc_auc"].mean().unstack()

    cats = sorted(p_piv.index.tolist())
    out_rows: list[dict[str, Any]] = []
    for cat in cats:
        out_rows.append(
            {
                "category": cat,
                "entropy94_mlp_auc": round(float(e_ser.loc[cat]), 4),
                "var94_mlp_auc": round(float(p_piv.loc[cat, "var94"]), 4),
                "std94_mlp_auc": round(float(p_piv.loc[cat, "std94"]), 4),
                "sobel94_mlp_auc": round(float(p_piv.loc[cat, "sobel94"]), 4),
                "ultratiny_64_auc": round(float(s_piv.loc[cat, "ultra_tiny_64x64"]), 4),
                "ultratiny_64_w2_auc": round(float(s_piv.loc[cat, "ultra_tiny_64x64_w2"]), 4),
                "tiny_resnet_64_auc": round(float(s_piv.loc[cat, "tiny_resnet_64x64"]), 4),
                "small_cnn_128_auc": round(float(t_piv.loc[cat, "small_cnn_b16"]), 4),
                "mobilenetv3_lp_auc": round(float(t_piv.loc[cat, "mobilenetv3_linear_probe"]), 4),
            }
        )
    out_csv = out_dir / "p1a_mvtec_per_category.csv"
    _write_csv(out_csv, out_rows)
    logger.info("Wrote 15-category MVTec AD table to %s", out_csv)


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Phase 1a GPU Pareto sweep + polarity canon + MVTec per-category.")
    p.add_argument(
        "--config",
        type=Path,
        default=PROJECT_ROOT / "configs" / "rigor" / "cnn_controls.toml",
        help="Path to cnn_controls.toml.",
    )
    p.add_argument(
        "--out-dir",
        type=Path,
        default=PROJECT_ROOT / "results" / "rigor" / "q2_controls",
        help="Output directory for CSVs.",
    )
    p.add_argument("--skip-stage1", action="store_true", help="Skip Stage 1 if already computed.")
    p.add_argument("--skip-stage2", action="store_true", help="Skip Stage 2 if already computed.")
    return p


def main(argv: list[str] | None = None) -> int:
    configure_logging()
    args = build_parser().parse_args(argv)
    try:
        device = select_device("cuda")
        logger.info("Phase 1a running on device: %s", device)
        rigor_cfg = load_rigor_cnn_config(args.config, PROJECT_ROOT)
        seeds = (42, 43, 44)

        mv_std = build_base_cnn_config(rigor_cfg, "mvtecad", inverted=False, pretrained=False)
        mv_inv = build_base_cnn_config(rigor_cfg, "mvtecad", inverted=True, pretrained=False)
        kol_std = build_base_cnn_config(rigor_cfg, "kolektorsdd2", inverted=False, pretrained=False)
        kol_inv = build_base_cnn_config(rigor_cfg, "kolektorsdd2", inverted=True, pretrained=False)
        categories = tuple(mv_std.subdatasets)

        mv_tuned = replace(mv_std, training=replace(mv_std.training, batch_size=16, early_stopping_patience=10))
        kol_tuned = replace(kol_std, training=replace(kol_std.training, batch_size=16, early_stopping_patience=10))

        sweep_csv = args.out_dir / "p1a_cnn_pareto_sweep.csv"
        pol_csv = args.out_dir / "p1a_polarity_canonicalization.csv"

        if not args.skip_stage1:
            _run_stage1_sweep(rigor_cfg, kol_tuned, mv_tuned, categories, seeds, device, sweep_csv)
        if not args.skip_stage2:
            _run_stage2_polarity_canon(
                rigor_cfg, kol_tuned, kol_inv, mv_tuned, mv_inv, categories, seeds, device, pol_csv
            )
        _run_stage3_mvtec_per_category(args.out_dir, sweep_csv)
        return 0
    except (OSError, ValueError, RuntimeError) as exc:
        logger.error("Phase 1a failed: %s", exc)
        raise SystemExit(f"error: {exc}") from exc


if __name__ == "__main__":
    raise SystemExit(main())
