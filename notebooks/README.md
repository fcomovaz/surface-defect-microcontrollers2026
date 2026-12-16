# Exploratory & Cloud Execution Notebooks (`notebooks/`)

Contains the reproducible notebook for end-to-end execution from preprocessed datasets:

- [`Entropy_Maps_Full_Run.ipynb`](Entropy_Maps_Full_Run.ipynb): runs Stages 0–7 end-to-end on Google Colab (GPU + CPU) across KolektorSDD2 and **all 15 MVTec-AD categories** (normal + inverted), using [`../configs/cnn/colab.toml`](../configs/cnn/colab.toml) and logging commands, durations, and exit codes to `results/colab_run_manifest.json`.

> [!NOTE]
> Timing measurements recorded on Colab reflect the session hardware logged in the manifest rather than a local workstation or physical microcontrollers. Reusable modules always reside in `src/`, not inside notebooks.
