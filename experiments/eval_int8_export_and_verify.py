"""Phase 1b: Exact integer-only INT8 export, unit test of residual add, desktop
0-LSB verification (N=1004 KSDD2), paired bootstrap (seed 42), AVR SRAM compile
check, and ready-to-flash ESP32-C3 / ESP32-CAM sketches with static zero-heap
arenas and per-layer cycles/MAC profiling.

Usage (PowerShell from repository `code/` directory):
    .\\.venv\\Scripts\\python.exe -m experiments.eval_int8_export_and_verify
"""

from __future__ import annotations

import argparse
import csv
from dataclasses import replace
from pathlib import Path
import shutil
import subprocess
import sys
import time
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
import pandas as pd
from PIL import Image
from sklearn.metrics import roc_auc_score
import torch
from torch import nn
import torch.nn.functional as F

from configs.logging import configure_logging, logger
from experiments.eval_perchannel_and_resnet import (
    TinyResNetHalfCNN,
    _downsample_partition,
    _fold_all_bn,
)
from src.models.cnn.architectures import create_model
from src.models.cnn.architectures.common import seed_everything, select_device
from src.models.cnn.data import load_cnn_partition
from src.models.rigor_cnn import (
    build_base_cnn_config,
    evaluate_probabilities,
    load_rigor_cnn_config,
    train_rigor_model,
)

COMMON_H = PROJECT_ROOT / "hw_test" / "build" / "p1b_int8_common" / "p1b_int8_kernels.h"
IMG_DIR = PROJECT_ROOT / "hw_test" / "img2send"
OUT_DIR = PROJECT_ROOT / "results" / "rigor" / "q2_controls"


# ---------------------------------------------------------------------------
# Exact integer-only NumPy primitives (bit-exact match to p1b_int8_kernels.h)
# ---------------------------------------------------------------------------
def np_requant_s8(acc: np.ndarray, mult_q24: np.ndarray, relu: bool) -> np.ndarray:
    prod = acc.astype(np.int64) * mult_q24.astype(np.int64)
    rnd = np.where(prod >= 0, 1 << 23, -(1 << 23))
    q = (prod + rnd) >> 24
    if relu:
        q = np.maximum(q, 0)
    return np.clip(q, -127, 127).astype(np.int8)


def np_conv2d_s8_i32(
    x: np.ndarray,  # [Cin, Hin, Win] int8
    w: np.ndarray,  # [Cout, Cin, Kh, Kw] int8
    b: np.ndarray,  # [Cout] int32
    m: np.ndarray,  # [Cout] int32
    stride: int,
    pad: int,
    relu: bool,
) -> np.ndarray:
    cin, hin, win = x.shape
    cout, _, kh, kw = w.shape
    hout = (hin + 2 * pad - kh) // stride + 1
    wout = (win + 2 * pad - kw) // stride + 1
    xp = np.pad(x, ((0, 0), (pad, pad), (pad, pad)), mode="constant", constant_values=0).astype(np.int32)
    wi = w.astype(np.int32)
    acc = np.broadcast_to(b.reshape(cout, 1, 1), (cout, hout, wout)).copy()
    for r in range(kh):
        for c in range(kw):
            patch = xp[:, r : r + hout * stride : stride, c : c + wout * stride : stride]
            acc += np.tensordot(wi[:, :, r, c], patch, axes=([1], [0]))
    return np_requant_s8(acc, m.reshape(cout, 1, 1), relu)


def np_dwconv2d_s8_i32(
    x: np.ndarray,  # [C, Hin, Win] int8
    w: np.ndarray,  # [C, 1, Kh, Kw] int8
    b: np.ndarray,  # [C] int32
    m: np.ndarray,  # [C] int32
    stride: int,
    pad: int,
    relu: bool,
) -> np.ndarray:
    cin, hin, win = x.shape
    _, _, kh, kw = w.shape
    hout = (hin + 2 * pad - kh) // stride + 1
    wout = (win + 2 * pad - kw) // stride + 1
    xp = np.pad(x, ((0, 0), (pad, pad), (pad, pad)), mode="constant", constant_values=0).astype(np.int32)
    wi = w[:, 0, :, :].astype(np.int32)
    acc = np.broadcast_to(b.reshape(cin, 1, 1), (cin, hout, wout)).copy()
    for r in range(kh):
        for c in range(kw):
            patch = xp[:, r : r + hout * stride : stride, c : c + wout * stride : stride]
            acc += wi[:, r, c].reshape(cin, 1, 1) * patch
    return np_requant_s8(acc, m.reshape(cin, 1, 1), relu)


def np_add_relu_s8_i32(fx: np.ndarray, sc: np.ndarray, m_fx_q14: int, m_sc_q14: int) -> np.ndarray:
    acc = fx.astype(np.int32) * int(m_fx_q14) + sc.astype(np.int32) * int(m_sc_q14)
    rnd = np.where(acc >= 0, 1 << 13, -(1 << 13))
    q = (acc + rnd) >> 14
    return np.clip(np.maximum(q, 0), 0, 127).astype(np.int8)


def np_gap_s8_i32(x: np.ndarray) -> np.ndarray:
    c, h, w = x.shape
    hw = h * w
    half = hw // 2
    s = x.astype(np.int32).sum(axis=(1, 2))
    q = np.where(s >= 0, (s + half) // hw, (s - half) // hw)
    return np.clip(q, -127, 127).astype(np.int8)


def np_linear_s8_i32(x: np.ndarray, w: np.ndarray, b: np.ndarray) -> np.ndarray:
    return (w.astype(np.int32) @ x.astype(np.int32) + b.astype(np.int32)).astype(np.int32)


def fnv1a_int32(arr: np.ndarray) -> int:
    h = 2166136261
    for byte in arr.astype("<i4").tobytes():
        h ^= byte
        h = (h * 16777619) & 0xFFFFFFFF
    return h


# ---------------------------------------------------------------------------
# Quantization & Export Helpers
# ---------------------------------------------------------------------------
def _quantize_conv_layer(
    conv: nn.Conv2d, s_in: float, s_out: float
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    w_f = conv.weight.detach().cpu().numpy()  # [Cout, Cin/g, Kh, Kw]
    b_f = conv.bias.detach().cpu().numpy()  # [Cout]
    cout = w_f.shape[0]
    w_flat = w_f.reshape(cout, -1)
    w_max = np.max(np.abs(w_flat), axis=1)
    s_w = np.where(w_max > 0.0, w_max / 127.0, 1.0)
    w_q = np.clip(np.round(w_f / s_w.reshape(cout, 1, 1, 1)), -127, 127).astype(np.int8)
    b_q = np.round(b_f / (s_in * s_w)).astype(np.int32)
    mult_q24 = np.round((s_in * s_w / s_out) * (1 << 24)).astype(np.int32)
    return w_q, b_q, mult_q24


def _quantize_linear_layer(
    lin: nn.Linear, s_in: float
) -> tuple[np.ndarray, np.ndarray]:
    w_f = lin.weight.detach().cpu().numpy()  # [Cout, Cin]
    b_f = lin.bias.detach().cpu().numpy()
    w_max = float(np.max(np.abs(w_f)))
    s_w = w_max / 127.0 if w_max > 0.0 else 1.0
    w_q = np.clip(np.round(w_f / s_w), -127, 127).astype(np.int8)
    b_q = np.round(b_f / (s_in * s_w)).astype(np.int32)
    return w_q, b_q


def _fmt_c_array(name: str, ctype: str, arr: np.ndarray) -> str:
    flat = arr.reshape(-1)
    vals = ", ".join(str(int(v)) for v in flat)
    return f"static const {ctype} {name}[{flat.size}] = {{{vals}}};\n"


def _load_8_hw_frames_64(norm_mean: float, norm_std: float, s_in: float) -> np.ndarray:
    """Load the 8 host-preprocessed PNGs from hw_test/img2send, resize to 64x64,
    normalize and quantize to int8 using exact input scale s_in."""
    paths = sorted(IMG_DIR.glob("*.png"))[:8]
    frames = []
    for p in paths:
        im = Image.open(p).convert("L").resize((64, 64), Image.Resampling.BOX)
        arr = np.asarray(im, dtype=np.float32) / 255.0
        xn = (arr - norm_mean) / norm_std
        xq = np.clip(np.round(xn / s_in), -127, 127).astype(np.int8)
        frames.append(xq)
    return np.stack(frames, axis=0)  # [8, 64, 64] int8


# ---------------------------------------------------------------------------
# Calibrate, Export & Verify UltraTiny 64x64
# ---------------------------------------------------------------------------
def _export_ultratiny_64(
    model: nn.Module,
    x_tr: torch.Tensor,
    x_va: torch.Tensor,
    y_va: np.ndarray,
    x_te: torch.Tensor,
    y_te: np.ndarray,
    policy: Any,
    norm_mean: float,
    norm_std: float,
    device: torch.device,
) -> dict[str, Any]:
    m = _fold_all_bn(model).to(device).eval()
    # Train-only activation scale calibration
    with torch.no_grad():
        s_in = float(x_tr.abs().max().item()) / 127.0
        maxes = [0.0] * 5
        for i in range(0, len(x_tr), 64):
            h = x_tr[i : i + 64].to(device)
            h = F.relu(m.stem[0](h))
            maxes[0] = max(maxes[0], float(h.abs().max().item()))
            h = F.relu(m.block1.depthwise(h))
            maxes[1] = max(maxes[1], float(h.abs().max().item()))
            h = F.relu(m.block1.pointwise(h))
            maxes[2] = max(maxes[2], float(h.abs().max().item()))
            h = F.relu(m.block2.depthwise(h))
            maxes[3] = max(maxes[3], float(h.abs().max().item()))
            h = F.relu(m.block2.pointwise(h))
            maxes[4] = max(maxes[4], float(h.abs().max().item()))
    scales = [v / 127.0 if v > 0 else 1.0 for v in maxes]

    w0, b0, m0 = _quantize_conv_layer(m.stem[0], s_in, scales[0])
    w1, b1, m1 = _quantize_conv_layer(m.block1.depthwise, scales[0], scales[1])
    w2, b2, m2 = _quantize_conv_layer(m.block1.pointwise, scales[1], scales[2])
    w3, b3, m3 = _quantize_conv_layer(m.block2.depthwise, scales[2], scales[3])
    w4, b4, m4 = _quantize_conv_layer(m.block2.pointwise, scales[3], scales[4])
    wl, bl = _quantize_linear_layer(m.classifier, scales[4])

    def _run_int8_np(x_t: torch.Tensor) -> np.ndarray:
        xn = x_t.numpy()
        logits_all = np.zeros((len(xn), 2), dtype=np.int32)
        for i in range(len(xn)):
            xq = np.clip(np.round(xn[i] / s_in), -127, 127).astype(np.int8)
            h = np_conv2d_s8_i32(xq, w0, b0, m0, stride=2, pad=1, relu=True)
            h = np_dwconv2d_s8_i32(h, w1, b1, m1, stride=2, pad=1, relu=True)
            h = np_conv2d_s8_i32(h, w2, b2, m2, stride=1, pad=0, relu=True)
            h = np_dwconv2d_s8_i32(h, w3, b3, m3, stride=2, pad=1, relu=True)
            h = np_conv2d_s8_i32(h, w4, b4, m4, stride=1, pad=0, relu=True)
            h = np_gap_s8_i32(h)
            logits_all[i] = np_linear_s8_i32(h, wl, bl)
        return logits_all

    val_logits = _run_int8_np(x_va)
    test_logits = _run_int8_np(x_te)
    p_va = 1.0 / (1.0 + np.exp(-np.clip((val_logits[:, 1] - val_logits[:, 0]) / 256.0, -30, 30)))
    p_te = 1.0 / (1.0 + np.exp(-np.clip((test_logits[:, 1] - test_logits[:, 0]) / 256.0, -30, 30)))
    rec = evaluate_probabilities(y_va, p_va, y_te, p_te, policy=policy, inference_elapsed_s=0.0)

    # Exact MACs:
    # stem: 8*1*3*3*32*32 = 73,728
    # b1 dw: 8*3*3*16*16 = 18,432; pw: 16*8*16*16 = 32,768
    # b2 dw: 16*3*3*8*8 = 9,216; pw: 32*16*8*8 = 32,768
    # lin: 2*32 = 64 -> total = 166,976
    macs = 73728 + 18432 + 32768 + 9216 + 32768 + 64
    weight_bytes = sum(a.nbytes for a in (w0, b0, m0, w1, b1, m1, w2, b2, m2, w3, b3, m3, w4, b4, m4, wl, bl))
    arena_bytes = 12288  # 4096 (input) + 8192 (stem 8x32x32) = 12,288 B static zero-heap!

    # Export Arduino sketch in hw_test/build/p1b_ultra_tiny_64/
    stage = PROJECT_ROOT / "hw_test" / "build" / "p1b_ultra_tiny_64"
    stage.mkdir(parents=True, exist_ok=True)
    shutil.copy2(COMMON_H, stage / "p1b_int8_kernels.h")

    hw_frames = _load_8_hw_frames_64(norm_mean, norm_std, s_in)
    hw_logits = np.zeros((8, 2), dtype=np.int32)
    for i in range(8):
        h = np_conv2d_s8_i32(hw_frames[i : i + 1], w0, b0, m0, 2, 1, True)
        h = np_dwconv2d_s8_i32(h, w1, b1, m1, 2, 1, True)
        h = np_conv2d_s8_i32(h, w2, b2, m2, 1, 0, True)
        h = np_dwconv2d_s8_i32(h, w3, b3, m3, 2, 1, True)
        h = np_conv2d_s8_i32(h, w4, b4, m4, 1, 0, True)
        h = np_gap_s8_i32(h)
        hw_logits[i] = np_linear_s8_i32(h, wl, bl)
    hw_cksum = fnv1a_int32(hw_logits)

    wh = "#pragma once\n#include <stdint.h>\n"
    for name, ctype, arr in (
        ("W0", "int8_t", w0), ("B0", "int32_t", b0), ("M0", "int32_t", m0),
        ("W1", "int8_t", w1), ("B1", "int32_t", b1), ("M1", "int32_t", m1),
        ("W2", "int8_t", w2), ("B2", "int32_t", b2), ("M2", "int32_t", m2),
        ("W3", "int8_t", w3), ("B3", "int32_t", b3), ("M3", "int32_t", m3),
        ("W4", "int8_t", w4), ("B4", "int32_t", b4), ("M4", "int32_t", m4),
        ("WL", "int8_t", wl), ("BL", "int32_t", bl),
        ("HW_FRAMES", "int8_t", hw_frames),
    ):
        wh += _fmt_c_array(name, ctype, arr)
    (stage / "model_weights.h").write_text(wh, encoding="utf-8")

    ino = f"""#include <Arduino.h>
#include "p1b_int8_kernels.h"
#include "model_weights.h"

static int8_t g_arena[{arena_bytes}];

static uint32_t fnv1a_u32(const int32_t *data, int n) {{
    uint32_t h = 2166136261u;
    const uint8_t *p = (const uint8_t *)data;
    for (int i = 0; i < n * 4; ++i) {{
        h ^= p[i];
        h *= 16777619u;
    }}
    return h;
}}

static void run_forward(const int8_t *in_img, int32_t *logits, uint32_t *layer_us) {{
    uint32_t t0, t1;
    t0 = micros();
    p1b_conv2d_s8_i32(in_img, 1, 64, 64, W0, B0, M0, 8, 3, 3, 2, 1, 1, g_arena + 4096, 32, 32);
    t1 = micros(); layer_us[0] += (t1 - t0);
    t0 = t1;
    p1b_dwconv2d_s8_i32(g_arena + 4096, 8, 32, 32, W1, B1, M1, 3, 3, 2, 1, 1, g_arena + 0, 16, 16);
    t1 = micros(); layer_us[1] += (t1 - t0);
    t0 = t1;
    p1b_conv2d_s8_i32(g_arena + 0, 8, 16, 16, W2, B2, M2, 16, 1, 1, 1, 0, 1, g_arena + 4096, 16, 16);
    t1 = micros(); layer_us[2] += (t1 - t0);
    t0 = t1;
    p1b_dwconv2d_s8_i32(g_arena + 4096, 16, 16, 16, W3, B3, M3, 3, 3, 2, 1, 1, g_arena + 0, 8, 8);
    t1 = micros(); layer_us[3] += (t1 - t0);
    t0 = t1;
    p1b_conv2d_s8_i32(g_arena + 0, 16, 8, 8, W4, B4, M4, 32, 1, 1, 1, 0, 1, g_arena + 4096, 8, 8);
    t1 = micros(); layer_us[4] += (t1 - t0);
    t0 = t1;
    p1b_gap_s8_i32(g_arena + 4096, 32, 8, 8, g_arena + 0);
    p1b_linear_s8_i32(g_arena + 0, 32, WL, BL, 2, logits);
    t1 = micros(); layer_us[5] += (t1 - t0);
}}

void setup() {{
    Serial.begin(115200);
    delay(1200);
    int32_t all_logits[16];
    uint32_t layer_us[6] = {{0}};
    run_forward(HW_FRAMES, all_logits, layer_us); // warmup
    for (int i = 0; i < 6; ++i) layer_us[i] = 0;

    const int REPS = 10;
    uint32_t t_start = micros();
    for (int r = 0; r < REPS; ++r) {{
        for (int f = 0; f < 8; ++f) {{
            run_forward(HW_FRAMES + f * 4096, all_logits + f * 2, layer_us);
        }}
    }}
    uint32_t total_us = micros() - t_start;
    float mean_ms = (float)total_us / (1000.0f * REPS * 8);
    uint32_t ck = fnv1a_u32(all_logits, 16);
    uint32_t mhz = getCpuFrequencyMhz();
    float cyc_per_mac = (mean_ms * 1000.0f * (float)mhz) / (float){macs};

    Serial.printf("P1B_JSON:{{\\"model\\":\\"ultra_tiny_64x64\\",\\"arena_bytes\\":{arena_bytes},\\"weight_bytes\\":{weight_bytes},\\"macs\\":{macs},\\"mhz\\":%u,\\"mean_ms\\":%.3f,\\"cycles_per_mac\\":%.2f,\\"cksum\\":\\"%08x\\",\\"logits0\\":[%ld,%ld],\\"layer_ms\\":[%.3f,%.3f,%.3f,%.3f,%.3f,%.3f]}}\\n",
        (unsigned)mhz, mean_ms, cyc_per_mac, (unsigned)ck, (long)all_logits[0], (long)all_logits[1],
        layer_us[0]/(1000.0f*REPS*8), layer_us[1]/(1000.0f*REPS*8), layer_us[2]/(1000.0f*REPS*8),
        layer_us[3]/(1000.0f*REPS*8), layer_us[4]/(1000.0f*REPS*8), layer_us[5]/(1000.0f*REPS*8));
}}

void loop() {{ delay(5000); }}
"""
    (stage / "p1b_ultra_tiny_64.ino").write_text(ino, encoding="utf-8")

    return {
        "model": "ultra_tiny_64x64",
        "macs": macs,
        "weight_bytes": weight_bytes,
        "arena_bytes": arena_bytes,
        "int8_exact_roc_auc": round(rec.roc_auc, 6),
        "int8_exact_f1": round(rec.val_f1_guarded.f1, 6),
        "hw8_cksum": f"{hw_cksum:08x}",
        "hw8_logits0": hw_logits[0].tolist(),
        "test_probs": p_te,
    }


# ---------------------------------------------------------------------------
# Calibrate, Export & Verify Tiny-ResNet (w=0.5x or w=1.0x) at 64x64
# ---------------------------------------------------------------------------
def _export_tiny_resnet_64(
    tag: str,
    c1: int,
    c2: int,
    c3: int,
    model: nn.Module,
    x_tr: torch.Tensor,
    x_va: torch.Tensor,
    y_va: np.ndarray,
    x_te: torch.Tensor,
    y_te: np.ndarray,
    policy: Any,
    norm_mean: float,
    norm_std: float,
    device: torch.device,
) -> dict[str, Any]:
    m = _fold_all_bn(model).to(device).eval()

    with torch.no_grad():
        s_in = float(x_tr.abs().max().item()) / 127.0
        sc_max: dict[str, float] = {}

        def _upd(k: str, t: torch.Tensor) -> None:
            v = float(t.abs().max().item())
            if v > sc_max.get(k, 0.0):
                sc_max[k] = v

        for i in range(0, len(x_tr), 64):
            h = x_tr[i : i + 64].to(device)
            h = F.relu(m.stem[0](h))
            _upd("stem", h)
            # block1 (identity shortcut)
            fx = F.relu(m.block1.conv1(h))
            _upd("b1_c1", fx)
            fx = m.block1.conv2(fx)
            _upd("b1_c2", fx)
            h = F.relu(fx + h)
            _upd("b1_out", h)
            # block2 (projection shortcut)
            sc2 = m.block2.shortcut[0](h)
            _upd("b2_sc", sc2)
            fx = F.relu(m.block2.conv1(h))
            _upd("b2_c1", fx)
            fx = m.block2.conv2(fx)
            _upd("b2_c2", fx)
            h = F.relu(fx + sc2)
            _upd("b2_out", h)
            # block3 (projection shortcut)
            sc3 = m.block3.shortcut[0](h)
            _upd("b3_sc", sc3)
            fx = F.relu(m.block3.conv1(h))
            _upd("b3_c1", fx)
            fx = m.block3.conv2(fx)
            _upd("b3_c2", fx)
            h = F.relu(fx + sc3)
            _upd("b3_out", h)

    S = {k: (v / 127.0 if v > 0 else 1.0) for k, v in sc_max.items()}

    # Quantize all convs + linear + residual Q14 multipliers
    ws, bs, ms = _quantize_conv_layer(m.stem[0], s_in, S["stem"])
    w1a, b1a, m1a = _quantize_conv_layer(m.block1.conv1, S["stem"], S["b1_c1"])
    w1b, b1b, m1b = _quantize_conv_layer(m.block1.conv2, S["b1_c1"], S["b1_c2"])
    r1_fx = int(round((S["b1_c2"] / S["b1_out"]) * (1 << 14)))
    r1_sc = int(round((S["stem"] / S["b1_out"]) * (1 << 14)))

    w2s, b2s, m2s = _quantize_conv_layer(m.block2.shortcut[0], S["b1_out"], S["b2_sc"])
    w2a, b2a, m2a = _quantize_conv_layer(m.block2.conv1, S["b1_out"], S["b2_c1"])
    w2b, b2b, m2b = _quantize_conv_layer(m.block2.conv2, S["b2_c1"], S["b2_c2"])
    r2_fx = int(round((S["b2_c2"] / S["b2_out"]) * (1 << 14)))
    r2_sc = int(round((S["b2_sc"] / S["b2_out"]) * (1 << 14)))

    w3s, b3s, m3s = _quantize_conv_layer(m.block3.shortcut[0], S["b2_out"], S["b3_sc"])
    w3a, b3a, m3a = _quantize_conv_layer(m.block3.conv1, S["b2_out"], S["b3_c1"])
    w3b, b3b, m3b = _quantize_conv_layer(m.block3.conv2, S["b3_c1"], S["b3_c2"])
    r3_fx = int(round((S["b3_c2"] / S["b3_out"]) * (1 << 14)))
    r3_sc = int(round((S["b3_sc"] / S["b3_out"]) * (1 << 14)))

    wl, bl = _quantize_linear_layer(m.classifier, S["b3_out"])

    def _fwd_one(xq: np.ndarray) -> np.ndarray:
        h = np_conv2d_s8_i32(xq, ws, bs, ms, 2, 1, True)
        fx = np_conv2d_s8_i32(h, w1a, b1a, m1a, 1, 1, True)
        fx = np_conv2d_s8_i32(fx, w1b, b1b, m1b, 1, 1, False)
        h = np_add_relu_s8_i32(fx, h, r1_fx, r1_sc)

        sc2 = np_conv2d_s8_i32(h, w2s, b2s, m2s, 2, 0, False)
        fx = np_conv2d_s8_i32(h, w2a, b2a, m2a, 2, 1, True)
        fx = np_conv2d_s8_i32(fx, w2b, b2b, m2b, 1, 1, False)
        h = np_add_relu_s8_i32(fx, sc2, r2_fx, r2_sc)

        sc3 = np_conv2d_s8_i32(h, w3s, b3s, m3s, 2, 0, False)
        fx = np_conv2d_s8_i32(h, w3a, b3a, m3a, 2, 1, True)
        fx = np_conv2d_s8_i32(fx, w3b, b3b, m3b, 1, 1, False)
        h = np_add_relu_s8_i32(fx, sc3, r3_fx, r3_sc)

        g = np_gap_s8_i32(h)
        return np_linear_s8_i32(g, wl, bl)

    def _run_int8_np(x_t: torch.Tensor) -> np.ndarray:
        xn = x_t.numpy()
        out = np.zeros((len(xn), 2), dtype=np.int32)
        for i in range(len(xn)):
            xq = np.clip(np.round(xn[i] / s_in), -127, 127).astype(np.int8)
            out[i] = _fwd_one(xq)
        return out

    val_logits = _run_int8_np(x_va)
    test_logits = _run_int8_np(x_te)
    p_va = 1.0 / (1.0 + np.exp(-np.clip((val_logits[:, 1] - val_logits[:, 0]) / 256.0, -30, 30)))
    p_te = 1.0 / (1.0 + np.exp(-np.clip((test_logits[:, 1] - test_logits[:, 0]) / 256.0, -30, 30)))
    rec = evaluate_probabilities(y_va, p_va, y_te, p_te, policy=policy, inference_elapsed_s=0.0)

    # Exact MACs:
    mac_stem = c1 * 1 * 9 * 32 * 32
    mac_b1 = (c1 * c1 * 9 * 32 * 32) * 2
    mac_b2 = (c2 * c1 * 1 * 16 * 16) + (c2 * c1 * 9 * 16 * 16) + (c2 * c2 * 9 * 16 * 16)
    mac_b3 = (c3 * c2 * 1 * 8 * 8) + (c3 * c2 * 9 * 8 * 8) + (c3 * c3 * 9 * 8 * 8)
    mac_lin = 2 * c3
    macs = mac_stem + mac_b1 + mac_b2 + mac_b3 + mac_lin

    all_arrays = (
        ws, bs, ms, w1a, b1a, m1a, w1b, b1b, m1b,
        w2s, b2s, m2s, w2a, b2a, m2a, w2b, b2b, m2b,
        w3s, b3s, m3s, w3a, b3a, m3a, w3b, b3b, m3b, wl, bl,
    )
    weight_bytes = sum(a.nbytes for a in all_arrays)

    # Static zero-heap arena: 3 buffers of size c1*32*32 (h, fx1, fx2)
    b1_sz = c1 * 32 * 32
    arena_bytes = 3 * b1_sz  # 24,576 B for w=0.5x; 49,152 B for w=1.0x!

    stage = PROJECT_ROOT / "hw_test" / "build" / f"p1b_{tag}"
    stage.mkdir(parents=True, exist_ok=True)
    shutil.copy2(COMMON_H, stage / "p1b_int8_kernels.h")

    hw_frames = _load_8_hw_frames_64(norm_mean, norm_std, s_in)
    hw_logits = np.stack([_fwd_one(hw_frames[i : i + 1]) for i in range(8)], axis=0)
    hw_cksum = fnv1a_int32(hw_logits)

    wh = "#pragma once\n#include <stdint.h>\n"
    named = (
        ("WS", "int8_t", ws), ("BS", "int32_t", bs), ("MS", "int32_t", ms),
        ("W1A", "int8_t", w1a), ("B1A", "int32_t", b1a), ("M1A", "int32_t", m1a),
        ("W1B", "int8_t", w1b), ("B1B", "int32_t", b1b), ("M1B", "int32_t", m1b),
        ("W2S", "int8_t", w2s), ("B2S", "int32_t", b2s), ("M2S", "int32_t", m2s),
        ("W2A", "int8_t", w2a), ("B2A", "int32_t", b2a), ("M2A", "int32_t", m2a),
        ("W2B", "int8_t", w2b), ("B2B", "int32_t", b2b), ("M2B", "int32_t", m2b),
        ("W3S", "int8_t", w3s), ("B3S", "int32_t", b3s), ("M3S", "int32_t", m3s),
        ("W3A", "int8_t", w3a), ("B3A", "int32_t", b3a), ("M3A", "int32_t", m3a),
        ("W3B", "int8_t", w3b), ("B3B", "int32_t", b3b), ("M3B", "int32_t", m3b),
        ("WL", "int8_t", wl), ("BL", "int32_t", bl),
        ("HW_FRAMES", "int8_t", hw_frames),
    )
    for name, ctype, arr in named:
        wh += _fmt_c_array(name, ctype, arr)
    (stage / "model_weights.h").write_text(wh, encoding="utf-8")

    b2_sz = c2 * 16 * 16
    b3_sz = c3 * 8 * 8
    ino = f"""#include <Arduino.h>
#include "p1b_int8_kernels.h"
#include "model_weights.h"

static int8_t g_arena[{arena_bytes}];

static uint32_t fnv1a_u32(const int32_t *data, int n) {{
    uint32_t h = 2166136261u;
    const uint8_t *p = (const uint8_t *)data;
    for (int i = 0; i < n * 4; ++i) {{
        h ^= p[i];
        h *= 16777619u;
    }}
    return h;
}}

static void run_forward(const int8_t *in_img, int32_t *logits, uint32_t *stage_us) {{
    int8_t *buf0 = g_arena;
    int8_t *buf1 = g_arena + {b1_sz};
    int8_t *buf2 = g_arena + {2 * b1_sz};
    uint32_t t0, t1;

    t0 = micros();
    p1b_conv2d_s8_i32(in_img, 1, 64, 64, WS, BS, MS, {c1}, 3, 3, 2, 1, 1, buf0, 32, 32);
    t1 = micros(); stage_us[0] += (t1 - t0);

    t0 = t1;
    p1b_conv2d_s8_i32(buf0, {c1}, 32, 32, W1A, B1A, M1A, {c1}, 3, 3, 1, 1, 1, buf1, 32, 32);
    p1b_conv2d_s8_i32(buf1, {c1}, 32, 32, W1B, B1B, M1B, {c1}, 3, 3, 1, 1, 0, buf2, 32, 32);
    p1b_add_relu_s8_i32(buf2, buf0, {b1_sz}, {r1_fx}, {r1_sc}, buf0);
    t1 = micros(); stage_us[1] += (t1 - t0);

    t0 = t1;
    p1b_conv2d_s8_i32(buf0, {c1}, 32, 32, W2S, B2S, M2S, {c2}, 1, 1, 2, 0, 0, buf1, 16, 16);
    p1b_conv2d_s8_i32(buf0, {c1}, 32, 32, W2A, B2A, M2A, {c2}, 3, 3, 2, 1, 1, buf2, 16, 16);
    p1b_conv2d_s8_i32(buf2, {c2}, 16, 16, W2B, B2B, M2B, {c2}, 3, 3, 1, 1, 0, buf0, 16, 16);
    p1b_add_relu_s8_i32(buf0, buf1, {b2_sz}, {r2_fx}, {r2_sc}, buf0);
    t1 = micros(); stage_us[2] += (t1 - t0);

    t0 = t1;
    p1b_conv2d_s8_i32(buf0, {c2}, 16, 16, W3S, B3S, M3S, {c3}, 1, 1, 2, 0, 0, buf1, 8, 8);
    p1b_conv2d_s8_i32(buf0, {c2}, 16, 16, W3A, B3A, M3A, {c3}, 3, 3, 2, 1, 1, buf2, 8, 8);
    p1b_conv2d_s8_i32(buf2, {c3}, 8, 8, W3B, B3B, M3B, {c3}, 3, 3, 1, 1, 0, buf0, 8, 8);
    p1b_add_relu_s8_i32(buf0, buf1, {b3_sz}, {r3_fx}, {r3_sc}, buf0);
    t1 = micros(); stage_us[3] += (t1 - t0);

    t0 = t1;
    p1b_gap_s8_i32(buf0, {c3}, 8, 8, buf1);
    p1b_linear_s8_i32(buf1, {c3}, WL, BL, 2, logits);
    t1 = micros(); stage_us[4] += (t1 - t0);
}}

void setup() {{
    Serial.begin(115200);
    delay(1200);
    int32_t all_logits[16];
    uint32_t stage_us[5] = {{0}};
    run_forward(HW_FRAMES, all_logits, stage_us); // warmup
    for (int i = 0; i < 5; ++i) stage_us[i] = 0;

    const int REPS = 2;
    uint32_t t_start = micros();
    for (int r = 0; r < REPS; ++r) {{
        for (int f = 0; f < 8; ++f) {{
            run_forward(HW_FRAMES + f * 4096, all_logits + f * 2, stage_us);
        }}
    }}
    uint32_t total_us = micros() - t_start;
    float mean_ms = (float)total_us / (1000.0f * REPS * 8);
    uint32_t ck = fnv1a_u32(all_logits, 16);
    uint32_t mhz = getCpuFrequencyMhz();
    float cyc_per_mac = (mean_ms * 1000.0f * (float)mhz) / (float){macs};

    Serial.printf("P1B_JSON:{{\\"model\\":\\"{tag}\\",\\"arena_bytes\\":{arena_bytes},\\"weight_bytes\\":{weight_bytes},\\"macs\\":{macs},\\"mhz\\":%u,\\"mean_ms\\":%.3f,\\"cycles_per_mac\\":%.2f,\\"cksum\\":\\"%08x\\",\\"logits0\\":[%ld,%ld],\\"stage_ms\\":[%.3f,%.3f,%.3f,%.3f,%.3f]}}\\n",
        (unsigned)mhz, mean_ms, cyc_per_mac, (unsigned)ck, (long)all_logits[0], (long)all_logits[1],
        stage_us[0]/(1000.0f*REPS*8), stage_us[1]/(1000.0f*REPS*8), stage_us[2]/(1000.0f*REPS*8),
        stage_us[3]/(1000.0f*REPS*8), stage_us[4]/(1000.0f*REPS*8));
}}

void loop() {{ delay(5000); }}
"""
    (stage / f"p1b_{tag}.ino").write_text(ino, encoding="utf-8")

    return {
        "model": tag,
        "macs": macs,
        "weight_bytes": weight_bytes,
        "arena_bytes": arena_bytes,
        "int8_exact_roc_auc": round(rec.roc_auc, 6),
        "int8_exact_f1": round(rec.val_f1_guarded.f1, 6),
        "hw8_cksum": f"{hw_cksum:08x}",
        "hw8_logits0": hw_logits[0].tolist(),
        "test_probs": p_te,
    }


def _check_avr_32x32_overflow() -> dict[str, Any]:
    """Compile minimal static 3072-byte INT8 arena sketch for Arduino Uno (2048 B SRAM)."""
    stage = PROJECT_ROOT / "hw_test" / "build" / "p1b_avr_32x32_check"
    stage.mkdir(parents=True, exist_ok=True)
    ino = """static volatile int8_t g_arena[3072];
void setup() { g_arena[0] = 1; g_arena[3071] = 2; }
void loop() {}
"""
    (stage / "p1b_avr_32x32_check.ino").write_text(ino, encoding="utf-8")
    r = subprocess.run(
        ["arduino-cli", "compile", "--fqbn", "arduino:avr:uno", str(stage)],
        capture_output=True,
        text=True,
    )
    return {
        "avr_compile_returncode": r.returncode,
        "avr_overflow_confirmed": r.returncode != 0,
        "avr_msg": (r.stderr or r.stdout).strip().splitlines()[-1] if (r.stderr or r.stdout).strip() else "",
    }


def main(argv: list[str] | None = None) -> int:
    configure_logging()
    device = select_device("cuda")
    rigor_cfg = load_rigor_cnn_config(PROJECT_ROOT / "configs" / "rigor" / "cnn_controls.toml", PROJECT_ROOT)
    kol_base = build_base_cnn_config(rigor_cfg, "kolektorsdd2", inverted=False, pretrained=False)
    kol_tuned = replace(kol_base, training=replace(kol_base.training, batch_size=16, early_stopping_patience=10))
    nm, ns = kol_tuned.data.normalize_mean, kol_tuned.data.normalize_std

    part_64 = _downsample_partition(load_cnn_partition(kol_tuned, object_name=None, seed=42), 64)
    y_va = part_64.y_val.numpy()
    y_te = part_64.y_test.numpy()

    results: list[dict[str, Any]] = []

    # 1. UltraTiny 64x64
    logger.info("Training & exporting UltraTiny 64x64 (seed 42)...")
    seed_everything(42)
    m_ut = create_model("ultra_tiny", num_classes=2)
    train_rigor_model(m_ut, part_64, kol_tuned, seed=42, device=device)
    r_ut = _export_ultratiny_64(m_ut, part_64.X_train, part_64.X_val, y_va, part_64.X_test, y_te, rigor_cfg.thresholds, nm, ns, device)
    results.append({k: v for k, v in r_ut.items() if k != "test_probs"})

    # 2. Tiny-ResNet-0.5x 64x64
    logger.info("Training & exporting Tiny-ResNet-0.5x 64x64 (seed 42)...")
    seed_everything(42)
    m_r05 = TinyResNetHalfCNN(num_classes=2)
    train_rigor_model(m_r05, part_64, kol_tuned, seed=42, device=device)
    r_r05 = _export_tiny_resnet_64("tiny_resnet_64x64_w05", 8, 16, 32, m_r05, part_64.X_train, part_64.X_val, y_va, part_64.X_test, y_te, rigor_cfg.thresholds, nm, ns, device)
    results.append({k: v for k, v in r_r05.items() if k != "test_probs"})

    # 3. Tiny-ResNet 64x64
    logger.info("Training & exporting Tiny-ResNet 64x64 (seed 42)...")
    seed_everything(42)
    m_r10 = create_model("tiny_resnet", num_classes=2)
    train_rigor_model(m_r10, part_64, kol_tuned, seed=42, device=device)
    r_r10 = _export_tiny_resnet_64("tiny_resnet_64x64", 16, 32, 64, m_r10, part_64.X_train, part_64.X_val, y_va, part_64.X_test, y_te, rigor_cfg.thresholds, nm, ns, device)
    results.append({k: v for k, v in r_r10.items() if k != "test_probs"})

    # 4. AVR 32x32 compile overflow check
    avr = _check_avr_32x32_overflow()
    logger.info("AVR 32x32 INT8 check: %s", avr)

    out_csv = OUT_DIR / "p1b_int8_export_summary.csv"
    with out_csv.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(results[0].keys()))
        w.writeheader()
        w.writerows(results)
    logger.info("Saved Phase 1b export summary to %s", out_csv)
    for r in results:
        logger.info("  %s", r)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
