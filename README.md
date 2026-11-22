# COMP1891 — Applications in AI and Data Science (2026/27)

Anonymous coursework code, data, models, and outputs repository accompanying the COMP1891 coursework report (submitted separately via the coursework portal).

## Repository Contents
- `COMP1891_Coursework.ipynb` — Single executed Jupyter notebook covering Sections A–E with embedded tables, metrics, and figures.
- `data/Property.csv` — Original Scenario 1 property dataset (unchanged).
- `data/Expressions/` — Six reference facial-expression images (`Angry`, `Frightful`, `Happy`, `Neutral`, `Sad`, `Surprised`), sampled from the FER2013 test split (disjoint from training and evaluation sets).
- `data/Employees_proxy/` — Documented 46-image stratified held-out FER2013 test proxy cohort + `labels.csv` (used when `data/Employees/` contains no images; placing the official Moodle `Employees` PNGs into `data/Employees/` switches evaluation automatically).
- `models/expression_cnn_6class.pt` — Trained 6-class PyTorch CNN checkpoint (~2.1 MB, trained from scratch on FER2013 with SHA-256 train/test deduplication).
- `models/blazeface_short_range.tflite` — Offline MediaPipe BlazeFace neural face detector (224 KB, Apache-2.0).
- `outputs/` — Exported figures (`.png`) and tables (`.csv`) embedded in the report.

## Reproducing Results
```bash
python -m pip install -r requirements.txt
jupyter lab COMP1891_Coursework.ipynb
```
- Sections **A** and **B** run fully offline from `data/Property.csv` (seed = `42`).
- Section **C** loads `models/expression_cnn_6class.pt` and `models/blazeface_short_range.tflite` by default (`RETRAIN = False`), and downloads the optional external comparison model `trpakov/vit-face-expression` from Hugging Face on first run.
- To retrain the custom CNN from scratch, set `RETRAIN = True` in Section C (requires `kagglehub` access to `msambare/fer2013`).
