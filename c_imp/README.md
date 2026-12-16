# Portable C99 Implementation (`c_imp/`)

Pure C99 implementation (desktop Windows x64 via MSVC `cl.exe` and microcontroller-ready for AVR, ESP8266, ESP32-CAM, and ESP32-C3) in **dual arithmetic mode** (`float32` and integer fixed-point `Q15` with zero `<math.h>` and zero `malloc`/`free` during inference) covering:

1. **Multiscale Entropy + Asymmetry Descriptor $\mathbf{x}_{94}$ (`runtime/cimp_descriptor.{h,c}`):**
   - Pixel quantization via 256-entry LUT (`lut_bin_quant.h`), fine $8\times 8$ histogram, bottom-up pyramidal summation ($8\times 8 \to 4\times 4 \to 2\times 2 \to 1\times 1$), Shannon entropy via LUT (`nlogn_full`, `term_per_level`, or `log2_mantissa` selectable in TOML), and 9 LR/TB/Rot180 asymmetry residuals.
2. **Folded Tabular Classifiers (`runtime/infra_sklearn.{h,c}`):**
   - `lr_dot`: linear core with folded `StandardScaler` (`cimp_dense_dot_f32` and `cimp_dense_dot_q15` / `_w32` with `int64_t` accumulator).
   - `mlp_16_dot`: 1-hidden-layer ReLU MLP with folded `StandardScaler` (`cimp_mlp_1hidden_f32` and `cimp_mlp_1hidden_q15`).
3. **7 Lightweight CNNs (`runtime/infra_pytorch.{h,c}`):**
   - Input normalization via `uint8 -> Qm.n` LUT, `conv2d` (`k=1/3/5`), `dwconv2d`, `relu`, `hardswish`, `hardsigmoid`, `maxpool2d_2x2`, `global_avgpool2d`, `linear`, residual `add`, and `scale_channels` (Squeeze-and-Excitation).
   - `q15` (`int16_t`) weights when within Flash budget, or automatic `int8_per_channel` (`torchvision_mobilenet`) with a static liveness-planned arena.
4. **Unified Dispatcher & Verification Binary (`runtime/cimp_pipeline.{h,c}`, `app/desktop_main.c`, `tests/test_runtime.c`):**
   - Separate selector and model timing via `QueryPerformanceCounter` (`cimp_platform.{h,c}`).

---

## Directory Layout

```text
c_imp/
├── runtime/
│   ├── cimp_fixed_point.h     # q7/q15/q31/q63 primitives, half-up rounding, saturation
│   ├── cimp_tensor.h          # NCHW [C, H, W] views and CIMP_OK / < 0 status codes
│   ├── cimp_platform.{h,c}    # Monotonic nanosecond clock (Win32 QPC / POSIX / MCU hook)
│   ├── cimp_descriptor.{h,c}  # Zero-malloc f32 and q15 x94-v1 extractor
│   ├── infra_sklearn.{h,c}    # f32/q15 kernels for lr_dot and mlp_16_dot
│   ├── infra_pytorch.{h,c}    # f32/q15 and q15_w8 (int8 per-channel) CNN kernels
│   └── cimp_pipeline.{h,c}    # Unified descriptor + ML + 7 CNNs dispatcher
├── app/
│   └── desktop_main.c         # Desktop parity and benchmarking CLI
├── tests/
│   ├── test_runtime.c         # Standalone C99 runtime unit tests
│   └── test_streaming.c       # Bit-exact Q15 streaming vs cimp_descriptor_x94_q15 (F32=0)
├── peers/
│   ├── cimp_peers.{h,c}       # Zero-malloc streaming Q15 C99 kernels for var94, std94, sobel94
│   └── peer_bench_main.c      # Bit-exact desktop parity (0 LSB) and MSVC Q15 benchmark
├── generated/                 # Auto-generated C99 headers/sources per target (gitignored)
└── build/                     # Compiled desktop .exe/.obj/.pdb binaries (gitignored)
```

---

## Embedded MCU Support (AVR, ESP8266, and ESP32)

`c_imp/runtime/` and `src/c_export/` include MCU compatibility guards without altering desktop parity:

1. **`extern "C"` guards:** All 7 headers in `c_imp/runtime/*.h` and generated `model_<name>.h` headers wrap declarations for direct Arduino (`.ino`) integration.
2. **`CIMP_ENABLE_F32` guard:** Defaults to `1` in `cimp_fixed_point.h`. Compiling with `-DCIMP_ENABLE_F32=0` (for `Q15`-only targets) excludes `<math.h>`, all `*_F32` arrays, and all `*_f32` functions.
3. **Flash storage (`CIMP_ROM` / `CIMP_ROM_READ_*`):** Places LUTs, weights, and tables in `PROGMEM` on `__AVR__` and `ESP8266` and reads via `pgm_read_*`; resolves to direct reads on desktop and ESP32.
4. **Streaming `Q15` API (`CIMP_DescStream`, `sizeof = 1,060` B):** Accepts `1, 2, 4, 8, or 16` image rows per strip (`cimp_desc_stream_init`, `cimp_desc_stream_push_rows`, `cimp_desc_stream_finish_q15`) with bit-exact parity against `cimp_descriptor_x94_q15`.
5. **Streaming C test (`c_imp/tests/test_streaming.c`):** Compiled with `/DCIMP_ENABLE_F32=0` via `build_c_streaming_test(cfg)` to verify bit-exact parity across strip sizes `1..16`.

---

## Manual Commands (PowerShell from `code/`)

### 1. Standard Dataset Workflow

```powershell
# KolektorSDD2
.\.venv\Scripts\python.exe -m experiments.export_c_pipeline --config configs/c_imp/kolektorsdd2.toml --dry-run
.\.venv\Scripts\python.exe -m experiments.export_c_pipeline --config configs/c_imp/kolektorsdd2.toml
.\.venv\Scripts\python.exe -m experiments.verify_c_pipeline --config configs/c_imp/kolektorsdd2.toml --benchmark --visualize
.\.venv\Scripts\python.exe -m experiments.visualize_c_pipeline --config configs/c_imp/kolektorsdd2.toml

# MVTec-AD (e.g. bottle; add --inverted for inverted variant)
.\.venv\Scripts\python.exe -m experiments.export_c_pipeline --config configs/c_imp/mvtec_ad.toml --object bottle
.\.venv\Scripts\python.exe -m experiments.verify_c_pipeline --config configs/c_imp/mvtec_ad.toml --object bottle --benchmark --visualize
```

### 2. Subsets & Direct Binary Execution

```powershell
# Export descriptor + tabular models only (skip CNNs)
.\.venv\Scripts\python.exe -m experiments.export_c_pipeline --config configs/c_imp/kolektorsdd2.toml --skip-cnn --compile

# Run compiled runtime unit tests
.\c_imp\build\_runtime_tests\cimp_test_runtime.exe

# Run descriptor + lr_dot in Q15
.\c_imp\build\kolektorsdd2\cimp_pipeline.exe `
  --manifest results/c_imp/kolektorsdd2/vectors/manifest.csv `
  --images-dir results/c_imp/kolektorsdd2/vectors/images `
  --mode descriptor --model lr_dot --arith q15 `
  --out-csv results/c_imp/kolektorsdd2/c_outputs/manual_lr_q15.csv `
  --bench-warmup 50 --bench-reps 300 `
  --bench-csv results/c_imp/kolektorsdd2/c_outputs/manual_bench_lr_q15.csv

# Verify handcrafted peers C99 Q15 parity & MCU budgets
.\.venv\Scripts\python.exe -m experiments.verify_peer_c99 --config configs/rigor/handcrafted_peers.toml
```

### 3. Automated C99 Tests

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -p "test_c_*.py" -v
.\.venv\Scripts\python.exe -m unittest discover understanding/15_c_migration_fixed_point/tests -v
```
