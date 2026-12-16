# Project Test Suites (`tests/`)

Automated unit and integration test suites: **`test_environment.py`** (CUDA check) + **41 `unittest` modules** in `tests/`, alongside **8 standalone lab suites** in `understanding/` and standalone C99 tests in [`c_imp/tests/test_runtime.c`](../c_imp/tests/test_runtime.c) and [`c_imp/tests/test_streaming.c`](../c_imp/tests/test_streaming.c).

---

## Running Tests (PowerShell from `code/`)

```powershell
# Full pytest run
.\.venv\Scripts\python.exe -m pytest -q tests

# 1. Environment & CUDA verification
.\.venv\Scripts\python.exe tests/test_environment.py

# 2. Preprocessing (letterboxing, masks, and polarity inversion)
.\.venv\Scripts\python.exe -m unittest tests/test_preprocessing.py tests/test_kolektorsdd2.py

# 3. CSV export (tabular schema, streaming, atomic writes)
.\.venv\Scripts\python.exe -m unittest tests/test_csv_export.py tests/test_kolektorsdd2_csv_export.py

# 4. Entropy maps, C99 kernel, and regional features (x85)
.\.venv\Scripts\python.exe -m unittest tests/test_entropy_maps.py tests/test_native_entropy.py tests/test_entropy_csv.py

# 5. Spatial asymmetry features (x85 -> x94)
.\.venv\Scripts\python.exe -m unittest tests/test_asymmetry_maps.py tests/test_asymmetry_csv.py

# 6. Supervised classification, ablation, and explainability (x94)
.\.venv\Scripts\python.exe -m unittest tests/test_descriptor_classifier.py

# 7. Lightweight CNNs and comparison
.\.venv\Scripts\python.exe -m unittest tests/test_cnn_architectures.py tests/test_cnn_config.py tests/test_cnn_data.py tests/test_cnn_train.py tests/test_cnn_evaluate.py tests/test_cnn_cli.py

# 8. Fair 100% CPU comparison and scientific profiling
.\.venv\Scripts\python.exe -m unittest tests/test_profiling_config.py tests/test_profiling_timing.py tests/test_profiling_descriptor_stages.py tests/test_profiling_classifier.py tests/test_profiling_cnn_layers.py tests/test_benchmark_cpu_fair_cli.py

# 9. C99 export, Q15 fixed-point parity, and visualization
.\.venv\Scripts\python.exe -m unittest discover -s tests -p "test_c_*.py" -v

# 10. Microcontroller hardware test bench (mocked transport & arduino-cli)
.\.venv\Scripts\python.exe -m unittest discover -s tests -p "test_hw_*.py" -v

# 11. Rigor controls & handcrafted peers (Var94/Std94/Sobel94)
.\.venv\Scripts\python.exe -m unittest tests/test_handcrafted_peers.py tests/test_rigor_tabular.py tests/test_rigor_cnn.py -v

# 12. Lab suites in understanding/
.\.venv\Scripts\python.exe understanding/03_entropy_benchmark/test_entropy.py
.\.venv\Scripts\python.exe understanding/04_lightweight_cnns/tests/test_models.py
.\.venv\Scripts\python.exe understanding/05_symmetry_features/tests/test_symmetry_features.py
.\.venv\Scripts\python.exe understanding/06_entropy_pyramid_descriptor/tests/test_descriptor.py
$env:PYTHONPATH = (Get-Location).Path; .\.venv\Scripts\python.exe understanding/07_descriptor_behavior/tests/test_behavior_helpers.py
.\.venv\Scripts\python.exe understanding/13_entropy_maps_optimization/tests/test_entropy_variants.py
.\.venv\Scripts\python.exe -m unittest understanding/14_ml_classifiers_mcu/tests/test_ml_classifiers_mcu.py -v
.\.venv\Scripts\python.exe -m unittest understanding/15_c_migration_fixed_point/tests/test_c_migration_fixed_point.py -v
```

> [!NOTE]
> `test_cnn_cli.py`, `test_cnn_config.py`, and `test_rigor_cnn.py` require generated `*-entropy-full.csv` metadata files in `data/csv/` (produced by the preprocessing + feature-extraction stages).

---

## Test Suite Inventory

| Suite | Scope | Notes |
|---|---|---|
| `test_environment.py` | Imports, CUDA allocation/transfer, GPU matmul, minimal forward pass | Requires NVIDIA CUDA GPU |
| `test_preprocessing.py`, `test_kolektorsdd2.py` | Centered 128×128 letterbox, grayscale, mask preservation, polarity inversion | Covers `src/preprocessing/` |
| `test_csv_export.py`, `test_kolektorsdd2_csv_export.py` | TOML loading, column schemas (16,391 / 16,389 cols), row-major flattening, atomic streaming | Covers `src/datasets/` |
| `test_entropy_maps.py`, `test_native_entropy.py`, `test_entropy_csv.py` | Bounds $[0, 1]$, determinism, `< 1e-12` parity across all 5 backends, C99 DLL, atomic CSV + sidecar | Covers `src/features/entropy_*` |
| `test_asymmetry_maps.py`, `test_asymmetry_csv.py` | Scale/kind validation, symmetry invariance, triangle inequalities, `< 1e-12` parity, atomic append | Covers `src/features/asymmetry_*` |
| `test_descriptor_classifier.py` | `ground_truth` exclusion, `presplit` vs `stratified`, RF/k-NN/DT/LR/`lr_dot`, ablation, 2D explainability | Covers `src/models/` |
| `test_cnn_*.py` | Exact parameter counts for 7 CNNs, `[B, 2]` output, split parity, training smoke test, CLI | Covers `src/models/cnn/` |
| `test_profiling_*.py`, `test_benchmark_cpu_fair_cli.py` | `device=cpu` enforcement, `gc` restore, thread pinning, `< 1e-12` stage parity, hook overhead, CLI | Covers `src/profiling/` |
| `test_c_export_*.py`, `test_c_pipeline_parity.py` | C99 TOML, Q15 rounding, Shannon LUTs, folded classifiers, CNN quantization, MSVC C99-vs-Python parity | Covers `src/c_export/` and `src/models/mlp_dot.py` |
| `test_hw_*.py`, `c_imp/tests/test_streaming.c` | `boards.toml`, CRC-16/CCITT-FALSE, binary framing, `MockMcuTransport` E2E, Q15 strip streaming parity (`1..16` rows, `<= 1200 B`), fit matrix, CLI | Covers `src/hw_test/` and streaming C99 |
| `test_handcrafted_peers.py`, `test_rigor_tabular.py`, `test_rigor_cnn.py` | $D_2/C_4/\mathbb{Z}_2$ & Q15 parity for `var94`/`std94`/`sobel94`/`sobel_l2_94`, 85/15 split parity, one-class MVTec, `val_f1_guarded`, ImageNet MobileNetV3, `PolarityAugmentedDataset` | Covers `src/features/handcrafted_peers.py` and rigor controls |
| `test_sci_plots.py`, `test_visualize_methodology.py`, `test_generate_paper_report.py` | 300 DPI plotting style, overlap-free Pareto label repulsion, methodology figures, report builder | Covers `src/visualization/` and reporting |
