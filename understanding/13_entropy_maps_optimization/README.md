# Lab 13: Entropy Map Optimization (NumPy Pyramid & C99 Single-Pass)

Validates single-pass fine-grid histogramming with bottom-up pyramidal summation in pure NumPy (`V1`/`V2`) and portable C99 (`V3`, `c_single_pass`), plus folded linear inference (`lr_dot`), maintaining $\le 1.89 \times 10^{-15}$ numerical parity.

## Usage (PowerShell from `code/`)

```powershell
.\.venv\Scripts\python.exe -m unittest understanding/13_entropy_maps_optimization/tests/test_entropy_variants.py -v
.\.venv\Scripts\python.exe understanding/13_entropy_maps_optimization/benchmark_entropy_variants.py --config configs/optimization/entropy_maps.toml
.\.venv\Scripts\python.exe understanding/13_entropy_maps_optimization/plot_entropy_optimization.py --config configs/optimization/entropy_maps.toml
```
