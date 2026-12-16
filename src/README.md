# Core Pipeline (`src/`)

Modular, reusable, and unit-tested modules for the formal research pipeline.

---

## Implemented Modules

### 1. `src/preprocessing/`

Geometric and photometric image preprocessing:

- `letterbox.py`:
  - `letterbox_to_square(image, size, pad_value=0, interpolation=LANCZOS)`: aspect-preserving resize with centered symmetric padding.
  - `to_grayscale(image)`: standardized single-channel `uint8` conversion (ITU-R 601 luma).
  - `invert_intensity(image)`: linear luminance inversion (`255 - x`).
- `mvtec_ad.py`:
  - `load_config(config_path, project_root)`: TOML parameter loading and strict validation.
  - `run(cfg, dry_run=False)`: batch processing of MVTec-AD with skip-existing, `LANCZOS` for images, `NEAREST` for defect masks, and optional inverted variant (`mvtec-ad-inverted`).
- `kolektorsdd2.py`:
  - `load_config(config_path, project_root)`: TOML loading and validation for KolektorSDD2.
  - `is_defective(mask, threshold=0)`: binary defect detection on native-resolution mask (`mask.max() > threshold`).
  - `discover_pairs(split_dir, cfg)` / `iter_pairs(split_dir, cfg)`: deterministic pairing of images and `_GT` masks, filtering invalid/orphan stems.
  - `process_pair(pair, split, cfg, dry_run=False)`: `good`/`defect` assignment, grayscale conversion, centered `128x128` letterboxing, and optional inversion.
  - `run(cfg, dry_run=False)`: split-wise batch processing excluding masks from output.

### 2. `src/datasets/`

Tabular serialization and dataset access:

- `mvtec_ad_csv.py`:
  - `load_csv_config(config_path, project_root)`: TOML export configuration loader.
  - `classify_type(defect_name, cfg)`: deterministic binary label assignment (`good` vs. `defect`).
  - `iter_records(cfg)`: structured deterministic discovery of image paths and provenance.
  - `load_pixels(path, image_size)`: defensive `uint8` reader validating `'L'` mode and `(image_size, image_size)` resolution.
  - `record_to_row(record, pixels)`: row-major (C-order) flattening with metadata and dimensions.
  - `export_csv(cfg, dry_run=False)`: atomic streaming writer (`.tmp` → `<dest>`) producing 16,391 columns.
- `kolektorsdd2_csv.py`:
  - `load_kolektor_csv_config(config_path, project_root)`: TOML export configuration loader for KolektorSDD2.
  - `classify_type(class_folder, cfg)`: deterministic binary class mapping (`good` vs. `defect`).
  - `iter_records(cfg)`: deterministic discovery ordered by split (`train`, `test`), class, and filename.
  - `build_header(cfg)`: 16,389-column schema (`split, type, file_name, px_00000...px_16383, width, height`).
  - `record_to_row(record, pixels)`: row-major flat row assembly.
  - `export_kolektor_csv(cfg, dry_run=False)`: atomic streaming CSV writer.

### 3. `src/features/`

Modular, vectorized extraction of visual features and entropy-asymmetry descriptors:

- `entropy_maps.py`:
  - `validate_grid_levels(levels, image_size)`: validates grid scales $g$ (no duplicates, within bounds).
  - `validate_bins(bins)`: validates histogram bin count $B \in [2, 256]$.
  - `build_quantization_lut(bins)` & `build_shannon_term_lut(n_pixels)` / `build_nlogn_lut(n_pixels)`: $O(1)$ precomputation of quantization and Shannon LUTs ($-p\log_2 p$ and $n\log_2 n$).
  - `build_entropy_plan(image_size, grid_levels, bins, backend="auto")`: immutable `EntropyPlan` freezing geometries, buffers, and LUTs for zero-recomputation multiscale execution.
  - `resolve_entropy_backend(backend, image_size, grid_levels, bins)`: multi-backend dispatch (`"auto"`, `"c_single_pass"`, `"numpy_finest_pyramid"`, `"numpy_fused_entropy"`, `"numpy_baseline"`).
  - `region_edges(size, g)`, `quantize_pixels(images, bins, lut=None)`, `region_histograms(quantized, g, bins)`, `normalized_entropy(counts, bins, term_lut=None)`.
  - `compute_entropy_features(images, grid_levels, bins, plan=None, backend=None)`: extracts concatenated $\sum g^2$ vector (85 features for `[1, 2, 4, 8]`) with $< 10^{-12}$ numerical parity across backends.
  - `feature_names(grid_levels, template)`: deterministic column naming (`E_1x1_r0_c0` .. `E_8x8_r7_c7`).
- `native_entropy.py` / `build_native.py` / `native/entropy_pyramid.{h,c}`:
  - C99 native kernel compiled to `src/features/native/build/entropy_pyramid.dll` (`configs/features/native_entropy.toml`) with zero-allocation `ctypes` wrapper (`NativeEntropyPlan`, `compute_entropy_features_c`).
- `entropy_csv.py`:
  - `load_entropy_config`, `validate_header`, `export_entropy_csv`: chunked streaming extraction with atomic `.tmp` replacement and JSON provenance sidecar (`x85`).
- `asymmetry_maps.py`:
  - `validate_scales`, `validate_kinds`, `asymmetry_column_names`, `entropy_column_names`, `reconstruct_grids`, `validate_entropy_values`, `compute_asymmetry_for_grid`, `compute_asymmetry_features`: vectorized computation of LR, TB, and Rot180 mean absolute asymmetry residuals (9 features, `schema x94-v1`).
- `asymmetry_csv.py`:
  - `load_asymmetry_config`, `validate_header`, `append_asymmetry_csv`: chunked streaming append ($\mathbf{x}_{85} \to \mathbf{x}_{94}$) with byte-for-byte metadata preservation and atomic replacement.
- `handcrafted_peers.py`:
  - `SUPPORTED_PEER_DESCRIPTORS = ("var94", "std94", "sobel94", "sobel_l2_94")`: matched-grid `[1, 2, 4, 8]` ($85$ cells) + identical $9$ $D_2$ asymmetry residuals with $\mathbb{Z}_2$ polarity invariance ($255 - I$).
  - `compute_peer_descriptor_f64(...)` and `compute_peer_descriptor_q15_single(...)`: vectorized float64 and bit-exact `Q15` references matching `c_imp/peers/`.

### 4. `src/models/`

Lightweight supervised classification, subset ablation, and spatial explainability on $\mathbf{x}_{94}$:

- `descriptor_classifier.py`:
  - `load_classification_config`, `resolve_feature_groups`, `load_and_split_descriptors` (strictly excluding `ground_truth`, supporting `presplit` and in-memory `stratified` splits).
  - `build_classifier`: `RandomForestClassifier`, `DecisionTreeClassifier`, `Pipeline(StandardScaler + KNeighborsClassifier | LogisticRegression)`, folded `LinearDotCoreClassifier` (`lr_dot`), and `MlpDotCoreClassifier` (`mlp_16_dot`).
  - `train_and_evaluate`, `run_subset_ablation` ($\Delta\text{F1}(\mathbf{x}_{94} - \mathbf{x}_{85})$), `compute_explainability` (Gini MDI / permutation / Fisher + 2D spatial heatmaps), and `run_evaluation_pipeline`.
- `mlp_dot.py`:
  - `MlpDotCoreClassifier` and `MlpHyperparams`: single-hidden-layer ReLU MLP with algebraically folded `StandardScaler` (`f32`/`Q15` inference with zero external runtime dependencies).
- `rigor_tabular.py` / `handcrafted_peers_eval.py` / `rigor_cnn.py`:
  - `rigor_tabular.py`: CPU-only controls on matched 85/15 splits (`load_matched_tabular_partition`), `ML 100%` vs `ML 85%` (seeds 42–44, `fixed_05`, `val_f1_unguarded`, `val_f1_guarded`), official MVTec one-class reference (`LedoitWolf` Mahalanobis + 5-NN), and importance-density checks.
  - `handcrafted_peers_eval.py`: paired evaluation (`lr_dot`, `mlp_16_dot`, MVTec one-class, zero-shot `Std -> Inv` transfer, Wilcoxon tests, and empirical $D_2/C_4/\mathbb{Z}_2$ verification) for `var94`, `std94`, `sobel94`, and `sobel_l2_94`.
  - `rigor_cnn.py`: multi-policy retrospective audit, `PretrainedMobileNetV3` (ImageNet), `PolarityAugmentedDataset` (`I -> -I`), non-degenerate `val_f1_guarded` thresholding, and multi-seed sweeps.
- `classification_plots.py`:
  - Confusion matrices, ROC/PR curves, subset ablation bar charts, explainability breakdowns, 2D spatial importance heatmaps, and 15-category MVTec-AD summaries.

### 5. `src/models/cnn/`

Training, evaluation, and benchmarking of lightweight convolutional architectures:

- `architectures/`: `UltraTinyCNN` (1.1k params), `DepthwiseSeparableCNN` (12.8k), `TinyCNN` (23.5k), `MobileNetLikeCNN` (70.7k), `TinyResidualCNN` (77.2k), `SmallCNN` (97.6k), and `TorchvisionMobileNet` (1.5M), registered via `registry.py` (`create_model`, `model_names`) and `common.py` (`seed_everything`, `select_device`, `model_stats`).
- `config.py`, `data.py` (`load_cnn_partition`, `InMemCnnDataset`), `train.py` (class-weighted cross-entropy, AdamW, cosine LR, PR-AUC early stopping), `evaluate.py` (`predict_proba`, `evaluate_cnn`), `benchmark.py` (`run_benchmark` with `perf_counter_ns`, `FlopCounterMode`, VRAM peak), and `report.py`.

### 6. `src/profiling/`

Fair **100% CPU** benchmarking, stage/layer profiling, non-parametric statistics, and reporting:

- `config.py`, `timing.py` (`disabled_gc`, `thread_limits`, Mann-Whitney U, 95% bootstrap CI), `environment.py`, `descriptor_stages.py` (end-to-end vs staged `< 1e-12` parity + scalability sweeps), `classifier_profile.py`, `cnn_layers.py` (per-layer hooks, `torch.profiler` ATen ops, cold start), and `report.py`.

### 7. `src/c_export/`

Deterministic C99 code generation, fixed-point quantization, Python-vs-C parity verification, and diagnostic plots:

- `config.py`, `fixed_point.py`, `luts.py`, `descriptor_reference.py`, `linear_export.py`, `cnn_graph.py`, `cnn_quantize.py`, `cnn_codegen.py`, `memory_plan.py`, `test_vectors.py`, `toolchain.py`, `build_c.py`, `parity.py`, `visualize_data.py`, `visualize_plots.py`, `peer_verification.py`.

### 8. `src/hw_test/`

Microcontroller hardware test bench (**PC → MCU → PC**):

- `config.py`, `protocol.py` (CRC-16/CCITT-FALSE, binary strip framing), `transport.py` (`SerialTransport`, `TcpTransport`), `images.py`, `firmware.py` (`arduino-cli` single-model sketch staging/build/flash), `session.py`, `fit_report.py`, `report.py`, `visualize.py`.

### 9. `src/visualization/`

Unified publication styling (`300 DPI`, Type-42 embedded fonts, colorblind-safe palettes, overlap-free Pareto label placement):

- `sci_plots.py`: `MdpiTheme`, `apply_mdpi_style(...)`, `place_non_overlapping_labels(...)`, `plot_x94_methodology_walkthrough(...)`, and `plot_polarity_inversion_comparison(...)`.

---

## Design Principles

- Zero hardcoded paths, parameters, or vocabularies: all external configuration lives in [configs/](../configs/README.md).
- Strict type annotations (`from __future__ import annotations`) and immutable dataclasses (`@dataclass(frozen=True, slots=True)`).
- Centralized structured logging via [`configs/logging.py`](../configs/logging.py) (`logging.getLogger("research")`).
- Reproducible entry points in [experiments/](../experiments/README.md) and automated verification in [tests/](../tests/README.md).
