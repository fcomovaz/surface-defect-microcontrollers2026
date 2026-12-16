# Entropy-Aware Region Selection for Efficient Embedded Vision

Reproducible codebase for **multiscale Shannon entropy + spatial asymmetry ($\mathbf{x}_{94}$)** defect detection, lightweight CNN baselines, fair 100% CPU profiling, portable C99 (`float32` / `Q15`) export, and live microcontroller (**PC → MCU → PC**) benchmarking across **MVTec-AD** (15 categories) and **KolektorSDD2**.

---

## 1. Environment Setup (Windows PowerShell)

All commands and tests run from the repository root (`code/`) using `.venv\Scripts\python.exe`:

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip setuptools wheel

# Install PyTorch (CUDA 12.6 build shown; or install CPU-only wheel if no GPU is present)
.\.venv\Scripts\python.exe -m pip install torch==2.14.0+cu126 torchvision==0.29.0+cu126 --index-url https://download.pytorch.org/whl/cu126

.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m pip check
```

### Optional: Build Native C99 Entropy Kernel

`entropy_backend = "auto"` in `configs/` resolves to `c_single_pass` when the compiled DLL exists and falls back to `numpy_finest_pyramid` otherwise (both are mathematically equivalent within $\le 1.89 \times 10^{-15}$):

```powershell
.\.venv\Scripts\python.exe -m src.features.build_native --config configs/features/native_entropy.toml --clean
.\.venv\Scripts\python.exe -m unittest tests/test_native_entropy.py -v
```

### Verify Installation

```powershell
.\.venv\Scripts\python.exe -m pytest -q tests
```

---

## 2. Repository Structure

* [`configs/`](configs/README.md): Declarative TOML configurations (`base.toml`, preprocessing, CSV export, entropy, asymmetry, classification, CNNs, profiling, C99 export, MCU hardware tests, rigor controls, reporting, visualization).
* [`src/`](src/README.md): Core modular Python library (`preprocessing/`, `datasets/`, `features/`, `models/`, `profiling/`, `c_export/`, `hw_test/`, `visualization/`).
* [`c_imp/`](c_imp/README.md): Portable zero-malloc C99 implementation (`f32` and `Q15`) for $\mathbf{x}_{94}$, folded tabular classifiers (`lr_dot`, `mlp_16_dot`), 7 CNNs, and handcrafted peer descriptors (`var94`, `std94`, `sobel94`).
* [`hw_test/`](hw_test/README.md): Microcontroller test bench (`arduino-cli` firmware staging, UART/WiFi binary protocol, AVR/ESP8266/ESP32/ESP32-C3 benchmarks).
* [`experiments/`](experiments/README.md): CLI entry points for every pipeline stage, rigor control, and figure generator.
* [`understanding/`](understanding/README.md): 15 self-contained exploratory & pedagogical labs (`01_patch_partition/` through `15_c_migration_fixed_point/`).
* [`tests/`](tests/README.md): Automated unit and integration test suites.
* [`results/`](results/README.md): Output directories for classification, CNNs, CPU profiling, C99 parity, MCU hardware runs, and rigor controls (generated artifacts are gitignored).
* [`notebooks/`](notebooks/README.md): End-to-end Google Colab execution notebook ([`Entropy_Maps_Full_Run.ipynb`](notebooks/Entropy_Maps_Full_Run.ipynb)).
* [`data/`](data/README.md): Raw dataset instructions, 128×128 grayscale preprocessed images, and CSV exports (excluded from Git).

---

## 3. Reproducing From Scratch

### Step 0: Raw Datasets

Download **MVTec-AD** and **KolektorSDD2** into `data/raw/` (see [`data/README.md`](data/README.md) for download links and citations):

```text
data/raw/mvtec-ad/<category>/{train/good, test/<defect>, ground_truth/<defect>}
data/raw/KolektorSDD2/{train,test}/N.png + N_GT.png
```

### Step 1: Preprocess to 128×128 Grayscale

Converts images to ITU-R 601 grayscale (`L`), optionally applies polarity inversion (`255 - I` before padding), resizes aspect-preserving (`LANCZOS` for images, `NEAREST` for masks), and centers onto a `128×128` canvas (`pad = 0`):

```powershell
.\.venv\Scripts\python.exe -m experiments.preprocess_mvtec_ad
.\.venv\Scripts\python.exe -m experiments.preprocess_mvtec_ad --inverted
.\.venv\Scripts\python.exe -m experiments.preprocess_kolektorsdd2
.\.venv\Scripts\python.exe -m experiments.preprocess_kolektorsdd2 --inverted
```

### Step 2: Export 128×128 Grayscale Pixel CSVs

Flattens each `128×128` grayscale image row-major into `px_00000..px_16383` (`data/csv/mvtec-ad.csv` and `data/csv/kolektorsdd2.csv`):

```powershell
.\.venv\Scripts\python.exe -m experiments.export_mvtec_ad_csv
.\.venv\Scripts\python.exe -m experiments.export_mvtec_ad_csv --inverted
.\.venv\Scripts\python.exe -m experiments.export_kolektorsdd2_csv
.\.venv\Scripts\python.exe -m experiments.export_kolektorsdd2_csv --inverted
```

### Step 3: Extract Multiscale Entropy ($\mathbf{x}_{85}$) & Spatial Asymmetry ($\mathbf{x}_{94}$)

```powershell
.\.venv\Scripts\python.exe -m experiments.export_entropy_maps --config configs/entropy/mvtec_ad.toml
.\.venv\Scripts\python.exe -m experiments.export_entropy_maps --config configs/entropy/mvtec_ad.toml --inverted
.\.venv\Scripts\python.exe -m experiments.export_entropy_maps --config configs/entropy/kolektorsdd2.toml
.\.venv\Scripts\python.exe -m experiments.export_entropy_maps --config configs/entropy/kolektorsdd2.toml --inverted

.\.venv\Scripts\python.exe -m experiments.append_asymmetry_features --config configs/asymmetry/mvtec_ad.toml
.\.venv\Scripts\python.exe -m experiments.append_asymmetry_features --config configs/asymmetry/mvtec_ad.toml --inverted
.\.venv\Scripts\python.exe -m experiments.append_asymmetry_features --config configs/asymmetry/kolektorsdd2.toml
.\.venv\Scripts\python.exe -m experiments.append_asymmetry_features --config configs/asymmetry/kolektorsdd2.toml --inverted
```

### Step 4: Classical ML, CNNs, CPU Profiling, C99 Export & Rigor Controls

```powershell
# Classical ML classification, ablation, and explainability
.\.venv\Scripts\python.exe -m experiments.evaluate_descriptors --config configs/classification/kolektorsdd2.toml --classifier all
.\.venv\Scripts\python.exe -m experiments.evaluate_descriptors --config configs/classification/mvtec_ad.toml --all-objects --classifier all

# Lightweight CNN baselines
.\.venv\Scripts\python.exe -m experiments.evaluate_cnn --config configs/cnn/kolektorsdd2.toml --model all
.\.venv\Scripts\python.exe -m experiments.evaluate_cnn --config configs/cnn/mvtec_ad.toml --all-objects --model all

# Fair 100% CPU profiling
.\.venv\Scripts\python.exe -m experiments.benchmark_cpu_fair --config configs/profiling/kolektorsdd2.toml
.\.venv\Scripts\python.exe -m experiments.benchmark_cpu_fair --config configs/profiling/mvtec_ad.toml --all-objects

# C99 export & parity verification
.\.venv\Scripts\python.exe -m experiments.export_c_pipeline --config configs/c_imp/kolektorsdd2.toml
.\.venv\Scripts\python.exe -m experiments.verify_c_pipeline --config configs/c_imp/kolektorsdd2.toml --benchmark --visualize

# Rigor controls & handcrafted peers
.\.venv\Scripts\python.exe -m experiments.evaluate_tabular_controls --config configs/rigor/tabular_controls.toml
.\.venv\Scripts\python.exe -m experiments.evaluate_cnn_controls --config configs/rigor/cnn_controls.toml
.\.venv\Scripts\python.exe -m experiments.evaluate_handcrafted_peers --config configs/rigor/handcrafted_peers.toml
.\.venv\Scripts\python.exe -m experiments.evaluate_rigor_supplements --config configs/rigor/supplements.toml
```

See [`experiments/README.md`](experiments/README.md) for the complete CLI reference and all available flags.
