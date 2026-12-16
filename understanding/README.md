# Exploratory & Educational Labs (`understanding/`)

Self-contained exploratory implementations, mathematical formulations, visualizations, and unit tests used to design and validate every component before promotion into `src/` and `c_imp/`.

---

## Lab Map

| Lab | Focus | Entry Points / Tests |
|---|---|---|
| [`01_patch_partition/`](01_patch_partition/README.md) | Patch geometry, border policies (`DROP`/`PARTIAL`/`PAD`), and exact reconstruction | `patch_partition.py` |
| [`02_histogram_benchmark/`](02_histogram_benchmark/README.md) | 8 methods for 256-bin histogram counting ($\Theta(N + 256)$) | `histogram_benchmark.py` |
| [`03_entropy_benchmark/`](03_entropy_benchmark/README.md) | Shannon entropy formulations E1–E5, LUTs, and ranking fidelity | `entropy_benchmark.py`, `test_entropy.py` |
| [`04_lightweight_cnns/`](04_lightweight_cnns/README.md) | 7 lightweight CNN architectures (1.1k–1.5M params), memory & CPU/CUDA reference | `tests/test_models.py`, `benchmark_inference.py` |
| [`05_symmetry_features/`](05_symmetry_features/README.md) | 9 spatial asymmetry residuals (LR, TB, Rot180) on entropy grids | `run_demo.py`, `tests/test_symmetry_features.py` |
| [`06_entropy_pyramid_descriptor/`](06_entropy_pyramid_descriptor/README.md) | Canonical multiscale extractor `image -> x94` (`schema x94-v1`) | `run_demo.py`, `tests/test_descriptor.py` |
| [`07_descriptor_behavior/`](07_descriptor_behavior/README.md) | 15 controlled perturbation experiments (noise, blur, contrast, synthetic defects) | `run_all.py`, `tests/test_behavior_helpers.py` |
| [`07_entropy_maps_vectorized/`](07_entropy_maps_vectorized/) | Visual walkthrough of vectorized $\mathbf{x}_{85}$ entropy map extraction | `explain_entropy_maps.py` |
| [`08_verify_mvtec_preprocessing/`](08_verify_mvtec_preprocessing/README.md) | Integrity verification of preprocessed 128×128 MVTec-AD images & masks | `verify.py` |
| [`09_verify_mvtec_csv/`](09_verify_mvtec_csv/README.md) | Bit-exact round-trip verification of 16,391-col MVTec-AD pixel CSV | `verify.py` |
| [`10_verify_kolektorsdd2/`](10_verify_kolektorsdd2/README.md) | Integrity verification of preprocessed 128×128 KolektorSDD2 images | `verify.py` |
| [`11_verify_kolektorsdd2_csv/`](11_verify_kolektorsdd2_csv/README.md) | Bit-exact round-trip verification of 16,389-col KolektorSDD2 pixel CSV | `verify.py` |
| [`12_profiling_stages/`](12_profiling_stages/README.md) | Stage-by-stage $\mathbf{x}_{94}$ and PyTorch CNN layer profiling walkthrough | `explain_profiling_stages.py` |
| [`13_entropy_maps_optimization/`](13_entropy_maps_optimization/README.md) | Single-pass fine-grid NumPy pyramid (`V1/V2`) & C99 kernel (`V3`) + `lr_dot` | `benchmark_entropy_variants.py`, `tests/test_entropy_variants.py` |
| [`14_ml_classifiers_mcu/`](14_ml_classifiers_mcu/README.md) | Folded MCU-ready ML classifiers & zero-malloc C99 kernels (`mlp_16_dot`, etc.) | `benchmark_classifiers.py`, `tests/test_ml_classifiers_mcu.py` |
| [`15_c_migration_fixed_point/`](15_c_migration_fixed_point/README.md) | Pre-C99 fixed-point `Qm.n` study, Shannon LUTs (`log2_mantissa`), Conv+BN folding | `01..04_*.py`, `tests/test_c_migration_fixed_point.py` |
