# Declarative Configurations (`configs/`)

Central directory for external parameters, hyperparameters, dataset paths, and experimental protocols in **TOML** format. No module under `src/` hardcodes parameters or paths: all configuration is loaded from here and dynamically anchored to the repository root via `pathlib.Path`.

---

## Core & Logging

| File | Role |
|---|---|
| [`base.toml`](base.toml) | Master paths for `mvtecad` and `kolektorsdd2` (`raw/`, `preprocessed/`, `csv/`, `-entropy`, `-entropy-full`, normal and inverted), list of the 15 MVTec-AD categories, and official splits |
| [`logging.py`](logging.py) | Shared `configure_logging()` setup (`logger = logging.getLogger("research")`, UTC) writing to console and `configs/logs/research.log` (gitignored) |

---

## Stage Subdirectories

| Subfolder | Files | Purpose | Primary Consumer |
|---|---|---|---|
| `preprocessing/` | `mvtec_ad.toml`, `kolektorsdd2.toml` | Target size (`128`), `pad_value = 0`, resampling (`LANCZOS`/`NEAREST`), `_GT` pairing, and `--inverted` | `experiments.preprocess_mvtec_ad`, `experiments.preprocess_kolektorsdd2` |
| `csv/` | `mvtec_ad.toml`, `kolektorsdd2.toml` | Row-major tabular export (`px_00000..px_16383`, metadata, and dimensions) | `experiments.export_mvtec_ad_csv`, `experiments.export_kolektorsdd2_csv` |
| `entropy/` | `mvtec_ad.toml`, `kolektorsdd2.toml` | Grids (`[1, 2, 4, 8]`), histogram bins (`bins = 16`), `chunk_size`, JSON sidecar, and `backend = "auto"` (`x85`) | `experiments.export_entropy_maps` |
| `features/` | `native_entropy.toml` | MSVC x64 build (`/O2 /LD /arch:AVX2 /fp:precise`) of `src/features/native/entropy_pyramid.c` into `src/features/native/build/` | `src.features.build_native`, `src.features.native_entropy` |
| `asymmetry/` | `mvtec_ad.toml`, `kolektorsdd2.toml` | Scales (`[2, 4, 8]`), symmetries (`lr`, `tb`, `rot180`), and `schema x94-v1` contract ($\mathbf{x}_{85} \to \mathbf{x}_{94}$) | `experiments.append_asymmetry_features` |
| `classification/` | `mvtec_ad.toml`, `kolektorsdd2.toml` | Splits (`stratified` 80/20 vs `presplit`), ablation subsets, models (`dt`, `knn`, `lr`, `lr_dot`, `mlp_16_dot`, `rf`), explainability, and outputs | `experiments.evaluate_descriptors` |
| `cnn/` | `mvtec_ad.toml`, `kolektorsdd2.toml`, `colab.toml` | 7 architectures, `AdamW`, `cosine`, 40 epochs, `val_f1` calibration, and `colab.toml` (`device = "cuda"`, `seeds = [42, 43, 44]`) | `experiments.evaluate_cnn`, [`notebooks/Entropy_Maps_Full_Run.ipynb`](../notebooks/Entropy_Maps_Full_Run.ipynb) |
| `profiling/` | `mvtec_ad.toml`, `kolektorsdd2.toml` | Strict 100% CPU protocol (`threads_list`, `batch_sizes`, warmup/repetitions, 95% bootstrap CI, Mann-Whitney U) and isolated CUDA reference | `experiments.benchmark_cpu_fair`, `experiments.profile_pipelines` |
| `c_imp/` | `mvtec_ad.toml`, `kolektorsdd2.toml` | MCU budgets (`flash_budget_bytes`, `sram_budget_bytes`, `psram_budget_bytes`), Shannon `log2_mantissa` LUT, fixed-point `Q15`/`int8_per_channel`, `f32` parity tolerances, and `[c_imp.visualization]` | `experiments.export_c_pipeline`, `experiments.verify_c_pipeline`, `experiments.visualize_c_pipeline` |
| `hw_test/` | `boards.toml`, `secrets.example.toml` | MCU board catalog (`nano`, `uno`, `nodemcu`, `esp32cam`, `esp32c3`), FQBN, Flash/RAM/PSRAM limits, binary framing (`chunk_bytes`, `CRC-16`), serial/TCP transport, latency thresholds, and WiFi template (`secrets.toml` gitignored) | `experiments.hw_test`, `src.hw_test.*` |
| `rigor/` | `tabular_controls.toml`, `cnn_controls.toml`, `handcrafted_peers.toml`, `supplements.toml` | Post-review controls: 85/15 tabular & MVTec one-class (`tabular_controls.toml`), CNN audit + `val_f1_guarded` + multi-seed + MobileNetV3 ImageNet + `pol_aug` (`cnn_controls.toml`), matched-grid handcrafted peers (`Var94`, `Std94`, `Sobel94`, `SobelL2_94`) and C99/MCU verification (`handcrafted_peers.toml`), and Proposition 1 + $16\times 16$ ablation (`supplements.toml`) | `experiments.evaluate_{tabular_controls,cnn_controls,handcrafted_peers,rigor_supplements}`, `experiments.verify_peer_c99`, `experiments.bench_peers_hw` |
| `reporting/` | `paper_report.toml` | Paths, object/texture category lists, matrix models, figure captions, and script traceability for report generation | `experiments.generate_paper_report` |
| `visualization/` | `methodology.toml`, `hw_test.toml` | 300 DPI publication palette, methodology/invariance figures, and MCU benchmark visual suite (`results/hw_test/figures/`) | `experiments.visualize_methodology`, `experiments.visualize_hw_test`, `src.visualization.sci_plots` |
| `optimization/` | `entropy_maps.toml` | Lab 13 configuration (`V0–V3`, `bins_list`, `image_sizes`, local MSVC build) | [`understanding/13_entropy_maps_optimization/`](../understanding/13_entropy_maps_optimization/README.md) |
| `understanding/` | `ml_classifiers_mcu.toml`, `c_migration_fixed_point.toml` | Lab 14 (folded ML classifiers & C99 kernels) and Lab 15 (`Qm.n` arithmetic, Shannon LUTs, BN folding, and `int64` requantization) | [`understanding/14_ml_classifiers_mcu/`](../understanding/14_ml_classifiers_mcu/README.md), [`understanding/15_c_migration_fixed_point/`](../understanding/15_c_migration_fixed_point/README.md) |
