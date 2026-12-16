"""Phase 9: Live silicon timing of TFLM-standard asymmetric-activation INT8 (-O3)
on ESP32-C3 (COM8) and ESP32-CAM (COM5) for UltraTiny 64, TR-0.5x 64, and TR-64,
plus desktop 0-LSB verification of live Arduino Uno (COM6) UltraTiny 32 streaming.

Asymmetric per-tensor INT8 activations follow TFLM:
  - Post-ReLU activations use zero_point = -128 (range [-128, 127] covering [0, vmax]).
  - Conv/DWConv inner loop computes ((int32_t)in_val - zp_in) * (int32_t)w_val.
  - Zero-padded border pixels equal zp_in in quantized space, so (in_val - zp_in) = 0.
  - Requantization adds zp_out (-128 after ReLU, 0 otherwise) and clamps to [-128, 127].

Usage (PowerShell from repository `code/` directory):
    .\\.venv\\Scripts\\python.exe -m experiments.run_asym_int8_live_esp32
"""

from __future__ import annotations

import csv
import json
from pathlib import Path
import re
import shutil
import subprocess
import sys
import time
from typing import Any

import serial

PROJECT_ROOT = Path(__file__).resolve().parents[1]
BUILD_ROOT = PROJECT_ROOT / "hw_test" / "build"
OUT_DIR = PROJECT_ROOT / "results" / "rigor" / "q2_controls"
OUT_CSV = OUT_DIR / "p9_asym_int8_live_esp32.csv"

BOARDS = (
    ("esp32c3", "COM8", "esp32:esp32:esp32c3:CDCOnBoot=cdc,PartitionScheme=huge_app"),
    ("esp32cam", "COM5", "esp32:esp32:esp32cam:PartitionScheme=huge_app"),
)

ASYM_KERNELS_H = r"""#ifndef P9_ASYM_INT8_KERNELS_H
#define P9_ASYM_INT8_KERNELS_H

#include <stdint.h>

static inline int8_t p9_requant_s8_asym(int32_t acc, int32_t mult_q24, int relu, int zp_out) {
    int64_t prod = (int64_t)acc * (int64_t)mult_q24;
    int32_t q = (int32_t)((prod + (prod >= 0 ? (1LL << 23) : -(1LL << 23))) >> 24);
    if (relu && q < 0) {
        q = 0;
    }
    q += zp_out;
    if (q > 127) {
        q = 127;
    } else if (q < -128) {
        q = -128;
    }
    return (int8_t)q;
}

#pragma GCC optimize("O3")
static inline void p9_conv2d_s8_asym(
    const int8_t * __restrict__ in, int cin, int hin, int win, int zp_in,
    const int8_t * __restrict__ w, const int32_t * __restrict__ bias, const int32_t * __restrict__ mult_q24,
    int cout, int kh, int kw, int stride, int pad, int relu, int zp_out,
    int8_t * __restrict__ out, int hout, int wout
) {
    const int in_hw = hin * win;
    const int out_hw = hout * wout;
    const int k_hw = kh * kw;
    if (kh == 3 && kw == 3 && pad == 1 && stride == 1) {
        for (int oc = 0; oc < cout; ++oc) {
            const int8_t *w_oc = w + oc * cin * 9;
            const int32_t b_oc = bias[oc];
            const int32_t m_oc = mult_q24[oc];
            int8_t *out_oc = out + oc * out_hw;
            for (int oh = 0; oh < hout; ++oh) {
                const int interior_h = (oh > 0 && oh < hout - 1);
                for (int ow = 0; ow < wout; ++ow) {
                    int32_t acc = b_oc;
                    if (interior_h && ow > 0 && ow < wout - 1) {
                        const int base = (oh - 1) * win + (ow - 1);
                        for (int ic = 0; ic < cin; ++ic) {
                            const int8_t *p = in + ic * in_hw + base;
                            const int8_t *wc = w_oc + ic * 9;
                            acc += ((int32_t)p[0] - zp_in) * wc[0] + ((int32_t)p[1] - zp_in) * wc[1] + ((int32_t)p[2] - zp_in) * wc[2];
                            p += win;
                            acc += ((int32_t)p[0] - zp_in) * wc[3] + ((int32_t)p[1] - zp_in) * wc[4] + ((int32_t)p[2] - zp_in) * wc[5];
                            p += win;
                            acc += ((int32_t)p[0] - zp_in) * wc[6] + ((int32_t)p[1] - zp_in) * wc[7] + ((int32_t)p[2] - zp_in) * wc[8];
                        }
                    } else {
                        const int ih0 = oh - 1;
                        const int iw0 = ow - 1;
                        for (int ic = 0; ic < cin; ++ic) {
                            const int8_t *in_ic = in + ic * in_hw;
                            const int8_t *wc = w_oc + ic * 9;
                            for (int r = 0; r < 3; ++r) {
                                const int ih = ih0 + r;
                                if ((unsigned)ih >= (unsigned)hin) continue;
                                const int8_t *in_row = in_ic + ih * win;
                                const int8_t *w_row = wc + r * 3;
                                for (int c = 0; c < 3; ++c) {
                                    const int iw = iw0 + c;
                                    if ((unsigned)iw < (unsigned)win) {
                                        acc += ((int32_t)in_row[iw] - zp_in) * (int32_t)w_row[c];
                                    }
                                }
                            }
                        }
                    }
                    out_oc[oh * wout + ow] = p9_requant_s8_asym(acc, m_oc, relu, zp_out);
                }
            }
        }
        return;
    }
    for (int oc = 0; oc < cout; ++oc) {
        const int8_t *w_oc = w + oc * cin * k_hw;
        const int32_t b_oc = bias[oc];
        const int32_t m_oc = mult_q24[oc];
        int8_t *out_oc = out + oc * out_hw;
        for (int oh = 0; oh < hout; ++oh) {
            const int ih0 = oh * stride - pad;
            for (int ow = 0; ow < wout; ++ow) {
                const int iw0 = ow * stride - pad;
                int32_t acc = b_oc;
                for (int ic = 0; ic < cin; ++ic) {
                    const int8_t *in_ic = in + ic * in_hw;
                    const int8_t *w_ic = w_oc + ic * k_hw;
                    for (int r = 0; r < kh; ++r) {
                        const int ih = ih0 + r;
                        if ((unsigned)ih >= (unsigned)hin) continue;
                        const int8_t *in_row = in_ic + ih * win;
                        const int8_t *w_row = w_ic + r * kw;
                        for (int c = 0; c < kw; ++c) {
                            const int iw = iw0 + c;
                            if ((unsigned)iw < (unsigned)win) {
                                acc += ((int32_t)in_row[iw] - zp_in) * (int32_t)w_row[c];
                            }
                        }
                    }
                }
                out_oc[oh * wout + ow] = p9_requant_s8_asym(acc, m_oc, relu, zp_out);
            }
        }
    }
}

#pragma GCC optimize("O3")
static inline void p9_dwconv2d_s8_asym(
    const int8_t * __restrict__ in, int cin, int hin, int win, int zp_in,
    const int8_t * __restrict__ w, const int32_t * __restrict__ bias, const int32_t * __restrict__ mult_q24,
    int kh, int kw, int stride, int pad, int relu, int zp_out,
    int8_t * __restrict__ out, int hout, int wout
) {
    const int in_hw = hin * win;
    const int out_hw = hout * wout;
    const int k_hw = kh * kw;
    for (int c = 0; c < cin; ++c) {
        const int8_t *in_c = in + c * in_hw;
        const int8_t *w_c = w + c * k_hw;
        const int32_t b_c = bias[c];
        const int32_t m_c = mult_q24[c];
        int8_t *out_c = out + c * out_hw;
        for (int oh = 0; oh < hout; ++oh) {
            const int ih0 = oh * stride - pad;
            for (int ow = 0; ow < wout; ++ow) {
                const int iw0 = ow * stride - pad;
                int32_t acc = b_c;
                for (int r = 0; r < kh; ++r) {
                    const int ih = ih0 + r;
                    if ((unsigned)ih >= (unsigned)hin) continue;
                    const int8_t *in_row = in_c + ih * win;
                    const int8_t *w_row = w_c + r * kw;
                    for (int k = 0; k < kw; ++k) {
                        const int iw = iw0 + k;
                        if ((unsigned)iw < (unsigned)win) {
                            acc += ((int32_t)in_row[iw] - zp_in) * (int32_t)w_row[k];
                        }
                    }
                }
                out_c[oh * wout + ow] = p9_requant_s8_asym(acc, m_c, relu, zp_out);
            }
        }
    }
}

#pragma GCC optimize("O3")
static inline void p9_add_relu_s8_asym(
    const int8_t *fx, int zp_fx, const int8_t *sc, int zp_sc, int n,
    int32_t m_fx_q14, int32_t m_sc_q14, int zp_out,
    int8_t *out
) {
    for (int i = 0; i < n; ++i) {
        int32_t acc = ((int32_t)fx[i] - zp_fx) * m_fx_q14 + ((int32_t)sc[i] - zp_sc) * m_sc_q14;
        int32_t q = (acc + (acc >= 0 ? (1 << 13) : -(1 << 13))) >> 14;
        if (q < 0) q = 0;
        q += zp_out;
        if (q > 127) q = 127;
        else if (q < -128) q = -128;
        out[i] = (int8_t)q;
    }
}

static inline void p9_gap_s8_asym(
    const int8_t *in, int cin, int h, int w, int8_t *out
) {
    const int hw = h * w;
    const int half = hw / 2;
    for (int c = 0; c < cin; ++c) {
        const int8_t *in_c = in + c * hw;
        int32_t sum = 0;
        for (int i = 0; i < hw; ++i) {
            sum += (int32_t)in_c[i];
        }
        int32_t q = (sum >= 0) ? ((sum + half) / hw) : ((sum - half) / hw);
        if (q > 127) q = 127;
        else if (q < -128) q = -128;
        out[c] = (int8_t)q;
    }
}

static inline void p9_linear_s8_asym(
    const int8_t *in, int cin, int zp_in,
    const int8_t *w, const int32_t *bias, int cout,
    int32_t *out_logits
) {
    for (int oc = 0; oc < cout; ++oc) {
        const int8_t *w_oc = w + oc * cin;
        int32_t acc = bias[oc];
        for (int ic = 0; ic < cin; ++ic) {
            acc += ((int32_t)in[ic] - zp_in) * (int32_t)w_oc[ic];
        }
        out_logits[oc] = acc;
    }
}

#endif
"""


def _stage_asym_ultratiny(src_name: str, dst_name: str) -> Path:
    src = BUILD_ROOT / src_name
    dst = BUILD_ROOT / dst_name
    if dst.exists():
        shutil.rmtree(dst)
    dst.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src / "model_weights.h", dst / "model_weights.h")
    (dst / "p9_asym_int8_kernels.h").write_text(ASYM_KERNELS_H, encoding="utf-8")
    ino = r"""#include <Arduino.h>
#include "p9_asym_int8_kernels.h"
#include "model_weights.h"

static int8_t g_arena[12288];
static char g_json_buf[512];

static uint32_t fnv1a_u32(const int32_t *data, int n) {
    uint32_t h = 2166136261u;
    const uint8_t *p = (const uint8_t *)data;
    for (int i = 0; i < n * 4; ++i) { h ^= p[i]; h *= 16777619u; }
    return h;
}

static void run_forward(const int8_t *in_img, int32_t *logits) {
    p9_conv2d_s8_asym(in_img, 1, 64, 64, 0, W0, BIAS0, M0, 8, 3, 3, 2, 1, 1, -128, g_arena + 4096, 32, 32);
    p9_dwconv2d_s8_asym(g_arena + 4096, 8, 32, 32, -128, W1, BIAS1, M1, 3, 3, 2, 1, 1, -128, g_arena + 0, 16, 16);
    p9_conv2d_s8_asym(g_arena + 0, 8, 16, 16, -128, W2, B2, M2, 16, 1, 1, 1, 0, 1, -128, g_arena + 4096, 16, 16);
    p9_dwconv2d_s8_asym(g_arena + 4096, 16, 16, 16, -128, W3, B3, M3, 3, 3, 2, 1, 1, -128, g_arena + 0, 8, 8);
    p9_conv2d_s8_asym(g_arena + 0, 16, 8, 8, -128, W4, B4, M4, 32, 1, 1, 1, 0, 1, -128, g_arena + 4096, 8, 8);
    p9_gap_s8_asym(g_arena + 4096, 32, 8, 8, g_arena + 0);
    p9_linear_s8_asym(g_arena + 0, 32, -128, WL, BL, 2, logits);
}

void setup() {
    Serial.begin(115200);
    delay(1200);
    int32_t all_logits[16];
    run_forward(HW_FRAMES, all_logits);
    const int REPS = 10;
    uint32_t t_start = micros();
    for (int r = 0; r < REPS; ++r) {
        for (int f = 0; f < 8; ++f) {
            run_forward(HW_FRAMES + f * 4096, all_logits + f * 2);
        }
    }
    uint32_t total_us = micros() - t_start;
    float mean_ms = (float)total_us / (1000.0f * REPS * 8);
    uint32_t ck = fnv1a_u32(all_logits, 16);
    uint32_t mhz = getCpuFrequencyMhz();
    float cyc_per_mac = (mean_ms * 1000.0f * (float)mhz) / 166976.0f;
    snprintf(g_json_buf, sizeof(g_json_buf),
        "P9_JSON:{\"model\":\"ultra_tiny_64x64_asymO3\",\"mhz\":%u,\"mean_ms\":%.3f,\"cycles_per_mac\":%.2f,\"cksum\":\"%08x\"}\n",
        (unsigned)mhz, mean_ms, cyc_per_mac, (unsigned)ck);
    Serial.print(g_json_buf);
}

void loop() { Serial.print(g_json_buf); delay(1500); }
"""
    (dst / f"{dst_name}.ino").write_text(ino, encoding="utf-8")
    return dst


def _stage_asym_resnet(src_name: str, dst_name: str, model_tag: str, c1: int, c2: int, c3: int, arena_b: int, macs: int) -> Path:
    src = BUILD_ROOT / src_name
    dst = BUILD_ROOT / dst_name
    if dst.exists():
        shutil.rmtree(dst)
    dst.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src / "model_weights.h", dst / "model_weights.h")
    (dst / "p9_asym_int8_kernels.h").write_text(ASYM_KERNELS_H, encoding="utf-8")
    # Read exact m_fx / m_sc add_relu constants from src .ino
    src_ino = list(src.glob("*.ino"))[0].read_text(encoding="utf-8")
    adds = re.findall(r"p1b_add_relu_s8_i32\([^,]+,\s*[^,]+,\s*(\d+),\s*(\d+),\s*(\d+),", src_ino)
    assert len(adds) == 3, f"Expected 3 add_relu calls in {src_name}, got {len(adds)}"
    b_stride = c1 * 32 * 32
    ino = f"""#include <Arduino.h>
#include "p9_asym_int8_kernels.h"
#include "model_weights.h"

static int8_t g_arena[{arena_b}];
static char g_json_buf[512];

static uint32_t fnv1a_u32(const int32_t *data, int n) {{
    uint32_t h = 2166136261u;
    const uint8_t *p = (const uint8_t *)data;
    for (int i = 0; i < n * 4; ++i) {{ h ^= p[i]; h *= 16777619u; }}
    return h;
}}

static void run_forward(const int8_t *in_img, int32_t *logits) {{
    int8_t *buf0 = g_arena;
    int8_t *buf1 = g_arena + {b_stride};
    int8_t *buf2 = g_arena + {2 * b_stride};

    p9_conv2d_s8_asym(in_img, 1, 64, 64, 0, WS, BS, MS, {c1}, 3, 3, 2, 1, 1, -128, buf0, 32, 32);

    p9_conv2d_s8_asym(buf0, {c1}, 32, 32, -128, W1A, B1A, M1A, {c1}, 3, 3, 1, 1, 1, -128, buf1, 32, 32);
    p9_conv2d_s8_asym(buf1, {c1}, 32, 32, -128, W1B, B1B, M1B, {c1}, 3, 3, 1, 1, 0, 0, buf2, 32, 32);
    p9_add_relu_s8_asym(buf2, 0, buf0, -128, {adds[0][0]}, {adds[0][1]}, {adds[0][2]}, -128, buf0);

    p9_conv2d_s8_asym(buf0, {c1}, 32, 32, -128, W2S, B2S, M2S, {c2}, 1, 1, 2, 0, 0, 0, buf1, 16, 16);
    p9_conv2d_s8_asym(buf0, {c1}, 32, 32, -128, W2A, B2A, M2A, {c2}, 3, 3, 2, 1, 1, -128, buf2, 16, 16);
    p9_conv2d_s8_asym(buf2, {c2}, 16, 16, -128, W2B, B2B, M2B, {c2}, 3, 3, 1, 1, 0, 0, buf0, 16, 16);
    p9_add_relu_s8_asym(buf0, 0, buf1, 0, {adds[1][0]}, {adds[1][1]}, {adds[1][2]}, -128, buf0);

    p9_conv2d_s8_asym(buf0, {c2}, 16, 16, -128, W3S, B3S, M3S, {c3}, 1, 1, 2, 0, 0, 0, buf1, 8, 8);
    p9_conv2d_s8_asym(buf0, {c2}, 16, 16, -128, W3A, B3A, M3A, {c3}, 3, 3, 2, 1, 1, -128, buf2, 8, 8);
    p9_conv2d_s8_asym(buf2, {c3}, 8, 8, -128, W3B, B3B, M3B, {c3}, 3, 3, 1, 1, 0, 0, buf0, 8, 8);
    p9_add_relu_s8_asym(buf0, 0, buf1, 0, {adds[2][0]}, {adds[2][1]}, {adds[2][2]}, -128, buf0);

    p9_gap_s8_asym(buf0, {c3}, 8, 8, buf1);
    p9_linear_s8_asym(buf1, {c3}, -128, WL, BL, 2, logits);
}}

void setup() {{
    Serial.begin(115200);
    delay(1200);
    int32_t all_logits[16];
    run_forward(HW_FRAMES, all_logits);
    const int REPS = 2;
    uint32_t t_start = micros();
    for (int r = 0; r < REPS; ++r) {{
        for (int f = 0; f < 8; ++f) {{
            run_forward(HW_FRAMES + f * 4096, all_logits + f * 2);
        }}
    }}
    uint32_t total_us = micros() - t_start;
    float mean_ms = (float)total_us / (1000.0f * REPS * 8);
    uint32_t ck = fnv1a_u32(all_logits, 16);
    uint32_t mhz = getCpuFrequencyMhz();
    float cyc_per_mac = (mean_ms * 1000.0f * (float)mhz) / (float){macs};
    snprintf(g_json_buf, sizeof(g_json_buf),
        "P9_JSON:{{\\"model\\":\\"{model_tag}\\",\\"mhz\\":%u,\\"mean_ms\\":%.3f,\\"cycles_per_mac\\":%.2f,\\"cksum\\":\\"%08x\\"}}\\n",
        (unsigned)mhz, mean_ms, cyc_per_mac, (unsigned)ck);
    Serial.print(g_json_buf);
}}

void loop() {{ Serial.print(g_json_buf); delay(1500); }}
"""
    (dst / f"{dst_name}.ino").write_text(ino, encoding="utf-8")
    return dst


def _read_json(port: str, timeout_s: float = 60.0) -> dict[str, Any]:
    ser = serial.Serial()
    ser.port = port
    ser.baudrate = 115200
    ser.timeout = 0.5
    ser.dtr = False
    ser.rts = False
    ser.open()
    try:
        ser.rts = True
        time.sleep(0.1)
        ser.rts = False
        t0 = time.perf_counter()
        while time.perf_counter() - t0 < timeout_s:
            raw = ser.readline()
            if not raw:
                continue
            line = raw.decode("utf-8", errors="replace").strip()
            if "P9_JSON:" in line:
                return json.loads(line.split("P9_JSON:", 1)[1].strip())
        raise TimeoutError(f"Timeout waiting for P9_JSON on {port}")
    finally:
        ser.close()


def main() -> int:
    stages = [
        ("ultra_tiny_64x64_asymO3", _stage_asym_ultratiny("p1b_ultra_tiny_64", "p9_asym_ultra_tiny_64")),
        (
            "tiny_resnet_64x64_w05_asymO3",
            _stage_asym_resnet(
                "p1b_tiny_resnet_64x64_w05",
                "p9_asym_tiny_resnet_05x",
                "tiny_resnet_64x64_w05_asymO3",
                8, 16, 32, 24576, 3088448,
            ),
        ),
        (
            "tiny_resnet_64x64_asymO3",
            _stage_asym_resnet(
                "p1b_tiny_resnet_64x64",
                "p9_asym_tiny_resnet_64",
                "tiny_resnet_64x64_asymO3",
                16, 32, 64, 49152, 12210176,
            ),
        ),
    ]

    rows: list[dict[str, Any]] = []
    ck_by_model: dict[str, set[str]] = {}
    for model_tag, dst in stages:
        ck_by_model[model_tag] = set()
        for board_name, port, fqbn in BOARDS:
            print(f"[{board_name} @ {port}] Compiling & flashing {model_tag}...", flush=True)
            rc = subprocess.run(["arduino-cli", "compile", "--fqbn", fqbn, str(dst)], capture_output=True, text=True, check=True)
            nums = [int(x) for x in re.findall(r"(\d+)\s+bytes", rc.stdout)]
            flash_b = nums[0] if len(nums) >= 1 else -1
            sram_b = nums[2] if len(nums) >= 3 else -1
            subprocess.run(["arduino-cli", "upload", "-p", port, "--fqbn", fqbn, str(dst)], capture_output=True, text=True, check=True)
            time.sleep(0.8)
            d = _read_json(port, timeout_s=90.0)
            ck_by_model[model_tag].add(d["cksum"].lower())
            rows.append({
                "board": board_name,
                "model": model_tag,
                "flash_bytes": flash_b,
                "static_sram_bytes": sram_b,
                "mean_ms": d["mean_ms"],
                "cycles_per_mac": d["cycles_per_mac"],
                "cksum": d["cksum"],
                "cross_isa_0lsb": 0,
            })
            print(f"  -> {board_name} {model_tag}: {d['mean_ms']:.3f} ms | {d['cycles_per_mac']:.2f} cyc/MAC | cksum={d['cksum']}", flush=True)

    for r in rows:
        r["cross_isa_0lsb"] = int(len(ck_by_model[r["model"]]) == 1)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    with OUT_CSV.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print(f"Saved {len(rows)} rows to {OUT_CSV}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
