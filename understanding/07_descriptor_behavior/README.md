# Lab 07: Controlled Descriptor Behavior Characterization

Evaluates $\mathbf{x}_{94}$ across 15 controlled perturbation suites (noise, blur, contrast, global intensity, resolution, defect size/strength/position, translation, and structural collisions).

## Usage (PowerShell from `code/`)

```powershell
$env:PYTHONPATH = (Get-Location).Path
.\.venv\Scripts\python.exe understanding/07_descriptor_behavior/tests/test_behavior_helpers.py
.\.venv\Scripts\python.exe understanding/07_descriptor_behavior/run_all.py
```
