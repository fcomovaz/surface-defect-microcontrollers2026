# Project Data (`data/`)

Large image datasets and CSV files are excluded from Git in [../.gitignore](../.gitignore) (only this README and `.gitkeep` placeholders are tracked), with paths and variants configured in [../configs/base.toml](../configs/base.toml).

## Directory Structure & Local Artifacts

Starting from raw datasets or from the 128×128 grayscale image CSVs (`mvtec-ad.csv` and `kolektorsdd2.csv`), the full feature-extraction, training, C99 export, and hardware benchmark pipeline can be reproduced from scratch:

```text
data/
├── raw/            # Unmodified original datasets (place here before preprocessing)
│   ├── mvtec-ad/<object>/{train/good, test/<defect>, ground_truth/<defect>}
│   └── KolektorSDD2/{train, test}/N.png + N_GT.png
├── preprocessed/   # 128x128 grayscale ('L') images with centered letterbox (pad=0)
│   ├── mvtec-ad/                  # Preserves binary masks {0, 255} (NEAREST)
│   ├── mvtec-ad-inverted/         # 255 - I images before padding; masks untouched
│   ├── KolektorSDD2/              # Split into good/defect via native mask
│   └── KolektorSDD2-inverted/     # 255 - I variant before padding
└── csv/            # 128x128 grayscale image CSVs and derived descriptor tables
    ├── mvtec-ad.csv               # 16,391 cols x 6,612 rows (px_00000..px_16383)
    └── kolektorsdd2.csv           # 16,389 cols x 3,335 rows (px_00000..px_16383)
```

To generate `preprocessed/` and `csv/` from `raw/`, or to compute derived `*-entropy*.csv` and `*-inverted*` tables from scratch, follow [../README.md](../README.md) or [../experiments/README.md](../experiments/README.md).

---

## Download MVTec-AD Dataset

```powershell
python -m pip install -U huggingface_hub
hf download foersben/mvtec-ad --repo-type dataset --local-dir ".\data\raw\mvtec-ad"
```

```bibtex
@inproceedings{bergmann2019mvtec,
  title={MVTec AD--A Comprehensive Real-World Dataset for Unsupervised Anomaly Detection},
  author={Bergmann, Paul and Fauser, Michael and Sattlegger, David and Steger, Carsten},
  booktitle={IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR)},
  pages={9584--9592},
  year={2019}
}
@article{bergmann2021mvtec,
  title={The MVTec Anomaly Detection Dataset: A Comprehensive Real-World Dataset for Unsupervised Anomaly Detection},
  author={Bergmann, Paul and Fauser, Michael and Sattlegger, David and Steger, Carsten},
  journal={International Journal of Computer Vision},
  volume={129},
  number={4},
  pages={1038--1059},
  year={2021},
  publisher={Springer}
}
```

---

## Download Kolektor Surface-Defect Dataset 2 (KolektorSDD2)

Available from the [official KolektorSDD2 page](https://www.vicos.si/resources/kolektorsdd2/).

```bibtex
@article{Bozic2021COMIND,
  author = {Bo{\v{z}}i{\v{c}}, Jakob and Tabernik, Domen and Sko{\v{c}}aj, Danijel},
  journal = {Computers in Industry},
  title = {{Mixed supervision for surface-defect detection: from weakly to fully supervised learning}},
  year = {2021}
}
```
