# Lab 15: Fixed-Point `Qm.n` & Pre-C99 Numerical Foundations

Validates `Q15` saturation/rounding, integer Shannon LUT modes (`nlogn_full`, `term_per_level`, `log2_mantissa`), analytical `Conv2d + BatchNorm2d` folding, and `int64_t` requantization prior to C99 deployment.

## Usage (PowerShell from `code/`)

```powershell
.\.venv\Scripts\python.exe -m unittest understanding/15_c_migration_fixed_point/tests/test_c_migration_fixed_point.py -v
.\.venv\Scripts\python.exe understanding/15_c_migration_fixed_point/01_q_formats.py --config configs/understanding/c_migration_fixed_point.toml
.\.venv\Scripts\python.exe understanding/15_c_migration_fixed_point/02_entropy_fixed_point.py --config configs/understanding/c_migration_fixed_point.toml
.\.venv\Scripts\python.exe understanding/15_c_migration_fixed_point/03_bn_folding.py --config configs/understanding/c_migration_fixed_point.toml
.\.venv\Scripts\python.exe understanding/15_c_migration_fixed_point/04_requantization.py --config configs/understanding/c_migration_fixed_point.toml
```
