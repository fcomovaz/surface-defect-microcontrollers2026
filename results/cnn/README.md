# Lightweight CNN Checkpoints & Evaluation (`results/cnn/`)

Stores convolutional models trained by `experiments.evaluate_cnn` (`src/models/cnn/`) on `128×128` grayscale images from `data/preprocessed/`, using the same data splits as the classical baseline (`seed = 42`).

Heavy artifacts (`.pt`, `.csv`, `.json`, `.png`) are excluded from Git via `.gitignore`.

---

## Directory Layout

```text
results/cnn/
├── kolektorsdd2/full/<model>/
├── kolektorsdd2-inverted/full/<model>/
├── mvtec-ad/<object>/<model>/              # all 15 MVTec-AD categories
└── mvtec-ad-inverted/<object>/<model>/     # all 15 inverted categories
```

Evaluated architectures (`<model>`):
`ultra_tiny` (`1,154` params), `ds_cnn` (`12,866`), `tiny_cnn` (`23,538`), `mobilenet_like` (`70,786`), `tiny_resnet` (`77,234`), `small_cnn` (`97,650`), and `torchvision_mobilenet` (`1,519,618`, random init).

---

## Per-Model Files

| File | Contents |
|---|---|
| `checkpoint.pt` | Best validation PR-AUC (`best_val_pr_auc`) weights, split metadata, and architecture; reused on CPU by `benchmark_cpu_fair.py` and `profile_pipelines.py` |
| `metrics_summary.json` | Test metrics (`val_f1`-calibrated and $\tau = 0.50$ reference), parameter counts, FLOPs, and train/inference timings |
| `training_history.csv` | Per-epoch `loss`, `accuracy`, `pr_auc`, `f1` (train & val) |
| `training_curves.png` | Loss and metric convergence plots |
| `confusion_matrix_and_curves.png` | Test confusion matrix, ROC curve, and Precision-Recall curve |

> [!WARNING]
> **Single-seed rule:** Pass `--seeds 42` to avoid overwriting canonical `seed = 42` outputs when sweeping multiple seeds. On very small validation splits (e.g., `mvtec-ad/bottle`, `N_val = 35`), unguarded `val_f1` calibration can collapse to predicting all-defect; use `experiments.evaluate_cnn_controls` (`val_f1_guarded`) for degenerate-threshold protection.

## Minimal Reproduction

```powershell
.\.venv\Scripts\python.exe -m experiments.evaluate_cnn --config configs/cnn/kolektorsdd2.toml --model all --seeds 42 --overwrite
.\.venv\Scripts\python.exe -m experiments.evaluate_cnn --config configs/cnn/kolektorsdd2.toml --model all --seeds 42 --inverted --overwrite
.\.venv\Scripts\python.exe -m experiments.evaluate_cnn --config configs/cnn/mvtec_ad.toml --object bottle --model all --seeds 42 --overwrite
.\.venv\Scripts\python.exe -m experiments.evaluate_cnn --config configs/cnn/mvtec_ad.toml --object bottle --model all --seeds 42 --inverted --overwrite
```
