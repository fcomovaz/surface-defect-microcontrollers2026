"""Phase 1a-fix GPU experiments:
1. Per-channel symmetric INT8 weight PTQ (TFLM standard) + train-only per-tensor
   activation calibration + INT8 val threshold recalibration on UltraTiny & Tiny-ResNet.
2. Complete Tiny-ResNet frontier: 32x32, 48x48, 64x64 (w=0.5x), and 64x64 (w=1x).
3. In-memory partition caching to avoid redundant disk I/O across models.

Usage (PowerShell from repository `code/` directory):
    .\\.venv\\Scripts\\python.exe -m experiments.eval_perchannel_and_resnet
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
import torch
from torch import nn
import torch.nn.functional as F

from configs.logging import configure_logging, logger
from src.models.cnn.architectures import create_model
from src.models.cnn.architectures.common import seed_everything, select_device
from src.models.cnn.architectures.ds_cnn import DepthwiseSeparableConv
from src.models.cnn.architectures.tiny_resnet import ResidualBlock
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
    """Width-scaled UltraTinyCNN with channels [8*w, 16*w, 32*w]."""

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


class TinyResNetHalfCNN(nn.Module):
    """Half-width TinyResidualCNN with channels [8, 16, 32] (~19.7K params)."""

    def __init__(self, num_classes: int = 2) -> None:
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(1, 8, 3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(8),
            nn.ReLU(),
        )
        self.block1 = ResidualBlock(8, 8)
        self.block2 = ResidualBlock(8, 16, stride=2)
        self.block3 = ResidualBlock(16, 32, stride=2)
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.classifier = nn.Linear(32, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.stem(x)
        x = self.block1(x)
        x = self.block2(x)
        x = self.block3(x)
        x = self.pool(x)
        return self.classifier(torch.flatten(x, 1))


@dataclass(frozen=True, slots=True)
class ModelSpec:
    tag: str
    arch: str
    img_size: int
    int8_arena_fused_bytes: int


SPECS: tuple[ModelSpec, ...] = (
    # UltraTiny family (re-evaluated with TFLM-standard per-channel INT8 weights)
    ModelSpec("ultra_tiny_32x32", "ultra_tiny", 32, 3 * 32 * 32),
    ModelSpec("ultra_tiny_48x48", "ultra_tiny", 48, 3 * 48 * 48),
    ModelSpec("ultra_tiny_64x64", "ultra_tiny", 64, 3 * 64 * 64),
    ModelSpec("ultra_tiny_64x64_w2", "ultra_tiny_w2", 64, 5 * 64 * 64),
    ModelSpec("ultra_tiny_96x96", "ultra_tiny", 96, 3 * 96 * 96),
    ModelSpec("ultra_tiny_128x128", "ultra_tiny", 128, 3 * 128 * 128),
    # Tiny-ResNet family frontier (32x32, 48x48, 64x64 w=0.5x, 64x64 w=1x)
    ModelSpec("tiny_resnet_32x32", "tiny_resnet", 32, 3 * 16 * 16 * 16),
    ModelSpec("tiny_resnet_48x48", "tiny_resnet", 48, 3 * 16 * 24 * 24),
    ModelSpec("tiny_resnet_64x64_w05", "tiny_resnet_w05", 64, 3 * 8 * 32 * 32),
    ModelSpec("tiny_resnet_64x64", "tiny_resnet", 64, 3 * 16 * 32 * 32),
)


def _build_model(spec: ModelSpec) -> nn.Module:
    if spec.arch == "ultra_tiny":
        return create_model("ultra_tiny", num_classes=2)
    if spec.arch == "ultra_tiny_w2":
        return UltraTinyWideCNN(width_mult=2, num_classes=2)
    if spec.arch == "tiny_resnet":
        return create_model("tiny_resnet", num_classes=2)
    if spec.arch == "tiny_resnet_w05":
        return TinyResNetHalfCNN(num_classes=2)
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
    scale = bn.weight.detach() * torch.rsqrt(bn.running_var.detach() + bn.eps)
    fused.weight.data.copy_(w * scale.view(-1, 1, 1, 1))
    fused.bias.data.copy_((b - bn.running_mean.detach()) * scale + bn.bias.detach())
    return fused


def _fold_all_bn(model: nn.Module) -> nn.Module:
    m = copy.deepcopy(model).eval()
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


def _sym_int8_per_channel_weight(w: torch.Tensor) -> torch.Tensor:
    """Symmetric per-output-channel INT8 weight quantization (TFLM standard)."""
    flat = w.view(w.shape[0], -1)
    max_abs = flat.abs().max(dim=1).values
    scales = torch.where(max_abs > 0.0, max_abs / 127.0, torch.ones_like(max_abs))
    view_shape = [w.shape[0]] + [1] * (w.ndim - 1)
    s = scales.view(*view_shape)
    return torch.clamp(torch.round(w / s), -127.0, 127.0) * s


@torch.no_grad()
def _evaluate_int8_ptq_per_channel(
    model: nn.Module,
    part: CnnDatasetPartition,
    device: torch.device,
    policy: Any,
    batch_size: int = 32,
) -> Any:
    """Per-channel weight + train-only per-tensor activation INT8 PTQ.
    Threshold tau* is recalibrated strictly on INT8 validation probabilities.
    """
    q_model = _fold_all_bn(model).to(device).eval()

    # 1. Per-channel symmetric INT8 weights ([-127, 127] along out_channels axis 0)
    for mod in q_model.modules():
        if isinstance(mod, (nn.Conv2d, nn.Linear)):
            mod.weight.data.copy_(_sym_int8_per_channel_weight(mod.weight.data))

    # 2. Calibrate input & activation scales STRICTLY on X_train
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

    # 3. Register activation quantizer hooks for val/test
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

    # Recalibrates val_f1_guarded threshold strictly on INT8 validation probabilities p_va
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
    p = argparse.ArgumentParser(description="Phase 1a-fix: per-channel INT8 PTQ + Tiny-ResNet frontier.")
    p.add_argument(
        "--config",
        type=Path,
        default=PROJECT_ROOT / "configs" / "rigor" / "cnn_controls.toml",
    )
    p.add_argument(
        "--out-csv",
        type=Path,
        default=PROJECT_ROOT / "results" / "rigor" / "q2_controls" / "p1a_fix_perchannel_frontier.csv",
    )
    return p


def main(argv: list[str] | None = None) -> int:
    configure_logging()
    args = build_parser().parse_args(argv)
    try:
        device = select_device("cuda")
        logger.info("Phase 1a-fix running on device: %s", device)
        rigor_cfg = load_rigor_cnn_config(args.config, PROJECT_ROOT)
        seeds = (42, 43, 44)

        mv_base = build_base_cnn_config(rigor_cfg, "mvtecad", inverted=False, pretrained=False)
        kol_base = build_base_cnn_config(rigor_cfg, "kolektorsdd2", inverted=False, pretrained=False)
        categories = tuple(mv_base.subdatasets)

        mv_tuned = replace(mv_base, training=replace(mv_base.training, batch_size=16, early_stopping_patience=10))
        kol_tuned = replace(kol_base, training=replace(kol_base.training, batch_size=16, early_stopping_patience=10))

        # Cache base 128x128 partitions in RAM once to avoid repeated disk I/O
        logger.info("Pre-loading 128x128 partitions into RAM (KSDD2 + 15 MVTec cats x 3 seeds)...")
        t_load = time.perf_counter()
        cache: dict[tuple[str, str, int], CnnDatasetPartition] = {}
        for seed in seeds:
            cache[("kolektorsdd2", "full", seed)] = load_cnn_partition(kol_tuned, object_name=None, seed=seed)
            for cat in categories:
                cache[("mvtec-ad", cat, seed)] = load_cnn_partition(mv_tuned, object_name=cat, seed=seed)
        logger.info("Pre-loaded %d partitions in %.1fs", len(cache), time.perf_counter() - t_load)

        rows: list[dict[str, Any]] = []
        t0 = time.perf_counter()
        for spec in SPECS:
            t_spec = time.perf_counter()
            n_params = sum(p.numel() for p in _build_model(spec).parameters())
            for ds_name, cfg_t, objs in (
                ("kolektorsdd2", kol_tuned, ("full",)),
                ("mvtec-ad", mv_tuned, categories),
            ):
                for cat in objs:
                    for seed in seeds:
                        seed_everything(seed)
                        part = _downsample_partition(cache[(ds_name, cat, seed)], spec.img_size)
                        model = _build_model(spec)
                        train_rigor_model(model, part, cfg_t, seed=seed, device=device)

                        rec_fp32, _, _ = evaluate_model_rigor(
                            model, part, device=device, batch_size=32, policy=rigor_cfg.thresholds
                        )
                        rec_int8 = _evaluate_int8_ptq_per_channel(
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
                                "fp32_f1_guarded": round(rec_fp32.val_f1_guarded.f1, 6),
                                "fp32_collapsed": int(rec_fp32.val_f1_guarded.test_collapsed),
                                "int8_pc_roc_auc": round(rec_int8.roc_auc, 6),
                                "int8_pc_f1_guarded": round(rec_int8.val_f1_guarded.f1, 6),
                                "int8_pc_collapsed": int(rec_int8.val_f1_guarded.test_collapsed),
                                "int8_pc_th_guarded": round(rec_int8.val_f1_guarded.threshold, 4),
                            }
                        )
            _write_csv(args.out_csv, rows)
            logger.info(
                "  Completed %s (params=%d, int8_fused=%d B) in %.1fs",
                spec.tag,
                n_params,
                spec.int8_arena_fused_bytes,
                time.perf_counter() - t_spec,
            )

        logger.info("Phase 1a-fix finished ALL 10 models in %.1fs (rows=%d)", time.perf_counter() - t0, len(rows))
        return 0
    except (OSError, ValueError, RuntimeError) as exc:
        logger.error("Phase 1a-fix failed: %s", exc)
        raise SystemExit(f"error: {exc}") from exc


if __name__ == "__main__":
    raise SystemExit(main())
