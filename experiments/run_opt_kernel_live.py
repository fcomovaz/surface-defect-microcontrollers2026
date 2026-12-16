"""Mini-fase 1c: Cheap scalar kernel optimization pass (-O3 + unrolled 3x3 interior
loop, zero bounds checks) on Tiny-ResNet-0.5x 64x64, flashed live on ESP32-C3 (COM8)
and ESP32-CAM (COM5) with 0-LSB verification (expected cksum: fd456e74).

Usage:
    .\.venv\Scripts\python.exe -m experiments.run_opt_kernel_live
"""

from __future__ import annotations

import csv
import json
from pathlib import Path
import re
import shutil
import subprocess
import time
from typing import Any

import serial

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_STAGE = PROJECT_ROOT / "hw_test" / "build" / "p1b_tiny_resnet_64x64_w05"
OPT_STAGE = PROJECT_ROOT / "hw_test" / "build" / "p1c_tiny_resnet_05x_opt"
OUT_CSV = PROJECT_ROOT / "results" / "rigor" / "q2_controls" / "p1c_opt_kernel_live.csv"

EXPECTED_CKSUM = "fd456e74"
BOARDS = (
    ("esp32c3", "COM8", "esp32:esp32:esp32c3:CDCOnBoot=cdc,PartitionScheme=huge_app"),
    ("esp32cam", "COM5", "esp32:esp32:esp32cam:PartitionScheme=huge_app"),
)

OPT_CONV_CODE = """#pragma GCC optimize("O3")
static inline void p1b_conv2d_s8_i32(
    const int8_t * __restrict__ in, int cin, int hin, int win,
    const int8_t * __restrict__ w, const int32_t * __restrict__ bias, const int32_t * __restrict__ mult_q24,
    int cout, int kh, int kw, int stride, int pad, int relu,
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
                            acc += (int32_t)p[0] * wc[0] + (int32_t)p[1] * wc[1] + (int32_t)p[2] * wc[2];
                            p += win;
                            acc += (int32_t)p[0] * wc[3] + (int32_t)p[1] * wc[4] + (int32_t)p[2] * wc[5];
                            p += win;
                            acc += (int32_t)p[0] * wc[6] + (int32_t)p[1] * wc[7] + (int32_t)p[2] * wc[8];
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
                                        acc += (int32_t)in_row[iw] * (int32_t)w_row[c];
                                    }
                                }
                            }
                        }
                    }
                    out_oc[oh * wout + ow] = p1b_requant_s8(acc, m_oc, relu);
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
                                acc += (int32_t)in_row[iw] * (int32_t)w_row[c];
                            }
                        }
                    }
                }
                out_oc[oh * wout + ow] = p1b_requant_s8(acc, m_oc, relu);
            }
        }
    }
}"""


def _stage() -> None:
    if OPT_STAGE.exists():
        shutil.rmtree(OPT_STAGE)
    shutil.copytree(SRC_STAGE, OPT_STAGE)
    (OPT_STAGE / "p1b_tiny_resnet_64x64_w05.ino").rename(OPT_STAGE / "p1c_tiny_resnet_05x_opt.ino")
    kh = OPT_STAGE / "p1b_int8_kernels.h"
    txt = kh.read_text(encoding="utf-8")
    # Replace p1b_conv2d_s8_i32 block
    start = txt.index("static inline void p1b_conv2d_s8_i32(")
    end = txt.index("/* Depthwise 2D convolution")
    kh.write_text(txt[:start] + OPT_CONV_CODE + "\n\n" + txt[end:], encoding="utf-8")


def _read_json(port: str, timeout_s: float = 45.0) -> dict[str, Any]:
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
            if "P1B_JSON:" in line:
                return json.loads(line.split("P1B_JSON:", 1)[1].strip())
        raise TimeoutError(f"Timeout on {port}")
    finally:
        ser.close()


def main() -> int:
    _stage()
    rows = []
    for board_name, port, fqbn in BOARDS:
        print(f"[{board_name} @ {port}] Compiling & flashing -O3 unrolled 0.5x...", flush=True)
        rc = subprocess.run(["arduino-cli", "compile", "--fqbn", fqbn, str(OPT_STAGE)], capture_output=True, text=True, check=True)
        nums = [int(x) for x in re.findall(r"(\d+)\s+bytes", rc.stdout)]
        flash_b = nums[0] if len(nums) >= 1 else -1
        sram_b = nums[2] if len(nums) >= 3 else -1
        subprocess.run(["arduino-cli", "upload", "-p", port, "--fqbn", fqbn, str(OPT_STAGE)], capture_output=True, text=True, check=True)
        time.sleep(0.8)
        d = _read_json(port)
        ok = d["cksum"].lower() == EXPECTED_CKSUM
        rows.append({
            "board": board_name,
            "model": "tiny_resnet_64x64_w05_optO3",
            "flash_bytes": flash_b,
            "static_sram_bytes": sram_b,
            "mean_ms": d["mean_ms"],
            "cycles_per_mac": d["cycles_per_mac"],
            "cksum": d["cksum"],
            "bit_exact_0lsb": int(ok),
        })
        print(f"  -> {board_name}: {d['mean_ms']:.3f} ms | {d['cycles_per_mac']:.2f} cyc/MAC | 0-LSB={'OK' if ok else 'FAIL'}", flush=True)

    with OUT_CSV.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
