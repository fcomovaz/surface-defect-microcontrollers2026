# Lab 03: Shannon Entropy Formulations & LUTs

Compares Shannon entropy formulations (E1–E5), lookup table quantization, numerical equivalence, and patch ranking fidelity.

## Usage (PowerShell from `code/`)

```powershell
.\.venv\Scripts\python.exe understanding/03_entropy_benchmark/test_entropy.py
.\.venv\Scripts\python.exe understanding/03_entropy_benchmark/entropy_benchmark.py --rounds 1 --entropy-repeats 2 --target-pixels 1000
.\.venv\Scripts\python.exe understanding/03_entropy_benchmark/analyze_results.py
```
