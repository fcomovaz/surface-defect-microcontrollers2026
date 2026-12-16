# Scientific Experiments (`experiments/`)

CLI entry points for all reproducible experiments in the repository (always invoke as a module from `code/`, e.g., `.\.venv\Scripts\python.exe -m experiments.<module>`). All scripts support `--help` and most support `--dry-run`.

---

## Quick Index

| Stage | CLI Module (`experiments/`) | Primary TOML Config | Primary Output |
|---|---|---|---|
| **01.** MVTec-AD Preprocessing (`128×128`) | `preprocess_mvtec_ad` | `configs/preprocessing/mvtec_ad.toml` | `data/preprocessed/mvtec-ad[-inverted]/` |
| **02.** MVTec-AD Pixel CSV (`16,391` cols) | `export_mvtec_ad_csv` | `configs/csv/mvtec_ad.toml` | `data/csv/mvtec-ad[-inverted].csv` |
| **03.** KolektorSDD2 Preprocessing (`128×128`) | `preprocess_kolektorsdd2` | `configs/preprocessing/kolektorsdd2.toml` | `data/preprocessed/KolektorSDD2[-inverted]/` |
| **04.** KolektorSDD2 Pixel CSV (`16,389` cols) | `export_kolektorsdd2_csv` | `configs/csv/kolektorsdd2.toml` | `data/csv/kolektorsdd2[-inverted].csv` |
| **05.** Multiscale Entropy Maps ($\mathbf{x}_{85}$) | `export_entropy_maps` | `configs/entropy/*.toml` | `data/csv/*-entropy.csv` + `.json` |
| **06.** Spatial Asymmetry ($\mathbf{x}_{85} \to \mathbf{x}_{94}$) | `append_asymmetry_features` | `configs/asymmetry/*.toml` | `data/csv/*-entropy-full.csv` + `.json` |
| **07.** ML Classification, Ablation & Explainability | `evaluate_descriptors` | `configs/classification/*.toml` | `results/classification/` |
| **08.** 7 Lightweight CNNs | `evaluate_cnn`, `compare_baseline_vs_cnn` | `configs/cnn/*.toml` | `results/cnn/`, `results/comparison/` |
| **09.** Fair 100% CPU Benchmark & Profiling | `benchmark_cpu_fair`, `profile_pipelines` | `configs/profiling/*.toml` | `results/comparison_cpu/`, `results/profiling/` |
| **10.** C99 Export, Parity & Visualization (`f32`/`q15`) | `export_c_pipeline`, `verify_c_pipeline`, `visualize_c_pipeline` | `configs/c_imp/*.toml` | `c_imp/generated/`, `c_imp/build/`, `results/c_imp/` |
| **11.** Microcontroller Hardware Test Bench (**PC → MCU → PC**) | `hw_test`, `visualize_hw_test` | `configs/hw_test/boards.toml`, `configs/visualization/hw_test.toml` | `hw_test/build/`, `results/hw_test/` |
| **12.** Methodology Figures (300 DPI) | `visualize_methodology` | `configs/visualization/methodology.toml` | `results/methodology/*.png` |
| **13.** Consolidated Summary Report | `generate_paper_report` | `configs/reporting/paper_report.toml` | `results/FINAL_PAPER_REPORT.md` |
| **14.** Tabular Rigor Controls (85/15 split, 3 seeds, one-class) | `evaluate_tabular_controls` | `configs/rigor/tabular_controls.toml` | `results/rigor/tabular/` |
| **15.** CNN Rigor Controls (`val_f1_guarded`, multi-seed, MobileNetV3, `pol_aug`) | `evaluate_cnn_controls` | `configs/rigor/cnn_controls.toml` | `results/rigor/cnn/` |
| **16.** Theoretical & Grid Supplements ($D_2/C_4/\mathbb{Z}_2$, $16\times 16$ `x353`) | `evaluate_rigor_supplements` | `configs/rigor/supplements.toml` | `results/rigor/supplements/` |
| **17.** Handcrafted Peers (`Var94`, `Std94`, `Sobel94`, `SobelL2_94`) + C99/MCU | `evaluate_handcrafted_peers`, `verify_peer_c99`, `bench_peers_hw` | `configs/rigor/handcrafted_peers.toml`, `configs/hw_test/boards.toml` | `results/rigor/peers/` |
| **18.** Extended Controls & Quantization Sweeps | `eval_pareto_sweep`, `eval_perchannel_and_resnet`, `eval_int8_export_and_verify`, `eval_asymmetric_ptq`, `eval_paired_bootstrap_ksdd2`, `eval_3seed_pr_fpr_curves`, `eval_3seed_paired_bootstrap`, `eval_streaming_ultratiny_avr`, `eval_asym_bootstrap`, `eval_r2_controls`, `eval_cnn_tuned`, `eval_cpu_controls`, `eval_round2_cpu`, `eval_round2_gpu`, `eval_round3_cpu`, `eval_kolektor_padding_control` | `configs/rigor/*.toml`, `configs/hw_test/boards.toml` | `results/rigor/` |
| **19.** Live MCU & Embedded Optimization Runs | `run_live_esp32`, `run_opt_all_live`, `run_opt_kernel_live`, `run_x94_optO3_live`, `run_all_x94_Os_O3_live`, `run_asym_int8_live_esp32`, `run_ultratiny64_live_esp32` | `configs/hw_test/boards.toml` | `results/hw_test/`, `results/rigor/` |
| **20.** Publication Figures & Metric Audits | `generate_baseline_figures`, `generate_enhanced_figures`, `generate_all_figures`, `audit_reported_metrics` | Reads `results/` | `results/figures/` |

---

## Usage Examples

### Preprocessing & 128×128 Grayscale CSV Export

```powershell
.\.venv\Scripts\python.exe -m experiments.preprocess_mvtec_ad --dry-run
.\.venv\Scripts\python.exe -m experiments.preprocess_mvtec_ad
.\.venv\Scripts\python.exe -m experiments.export_mvtec_ad_csv

.\.venv\Scripts\python.exe -m experiments.preprocess_kolektorsdd2
.\.venv\Scripts\python.exe -m experiments.export_kolektorsdd2_csv
```

### Feature Extraction ($\mathbf{x}_{85} \to \mathbf{x}_{94}$)

```powershell
.\.venv\Scripts\python.exe -m experiments.export_entropy_maps --config configs/entropy/mvtec_ad.toml
.\.venv\Scripts\python.exe -m experiments.append_asymmetry_features --config configs/asymmetry/mvtec_ad.toml
```

### Classification & CNN Baselines

```powershell
.\.venv\Scripts\python.exe -m experiments.evaluate_descriptors --config configs/classification/mvtec_ad.toml --all-objects --classifier all
.\.venv\Scripts\python.exe -m experiments.evaluate_cnn --config configs/cnn/mvtec_ad.toml --all-objects --model all
```

### Fair 100% CPU Profiling & C99 / Hardware Benchmarks

```powershell
.\.venv\Scripts\python.exe -m experiments.benchmark_cpu_fair --config configs/profiling/kolektorsdd2.toml
.\.venv\Scripts\python.exe -m experiments.export_c_pipeline --config configs/c_imp/kolektorsdd2.toml
.\.venv\Scripts\python.exe -m experiments.verify_c_pipeline --config configs/c_imp/kolektorsdd2.toml --benchmark
.\.venv\Scripts\python.exe -m experiments.hw_test boards --config configs/hw_test/boards.toml
```
