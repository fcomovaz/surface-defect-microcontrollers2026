# Lab 14: Embedded ML Classifiers & Zero-Malloc C99 Kernels

Exploratory comparison of 9 compact ML classifiers (folded linear cores, single-hidden-layer ReLU MLPs, LDA, linear SVC, Gaussian NB, GBDT) with C99 parity and Flash/MAC accounting.

## Usage (PowerShell from `code/`)

```powershell
.\.venv\Scripts\python.exe -m unittest understanding/14_ml_classifiers_mcu/tests/test_ml_classifiers_mcu.py -v
.\.venv\Scripts\python.exe understanding/14_ml_classifiers_mcu/benchmark_classifiers.py --config configs/understanding/ml_classifiers_mcu.toml
.\.venv\Scripts\python.exe understanding/14_ml_classifiers_mcu/plot_results.py --config configs/understanding/ml_classifiers_mcu.toml
```
