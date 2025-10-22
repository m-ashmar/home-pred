Home Price Prediction

Overview

This repository contains a small, production-leaning workflow for predicting home prices from tabular data. It includes:

- A clean Python package in `src/home_pred` for data I/O, EDA helpers, preprocessing, and modeling.
- A CLI in `scripts/make_submission.py` that trains a LightGBM model with cross‑validation and writes a `submission.csv`.
- Basic tests scaffolding in `tests/` (extend as needed).

The focus is on reproducibility and clarity. Data science explorations from initial scripts were distilled into maintainable modules and a simple command interface.

Project Structure

```
home-pred/
  src/home_pred/
    __init__.py
    io.py
    eda.py
    preprocess.py
    pipeline.py
    models.py
  scripts/
    make_submission.py
  tests/
  train.csv            # not committed; local data
  test.csv             # not committed; local data
  README.md
  requirements.txt
  .gitignore
  Makefile
```

Quickstart

1) Create and activate a virtual environment

```
python3 -m venv .venv
source .venv/bin/activate
```

2) Install dependencies

```
pip install -r requirements.txt
```

3) Place data files

Put `train.csv` and `test.csv` in the project root. The `test.csv` must contain an `ID` column. Both files are ignored by git.

4) Generate a submission

```
python scripts/make_submission.py --train train.csv --test test.csv --out submission.csv
```

You can also use the Makefile shortcut:

```
make submit
```

Modeling Notes

- Features: basic engineered features such as property age, geo clusters from latitude/longitude, seasonality flags, room density, and bathroom/bedroom ratio.
- Preprocessing: drop constant/high‑missing columns, impute numeric (median) and categorical (mode), one‑hot encode, and robustly scale numeric features.
- Model: LightGBM trained with K‑Fold cross‑validation; test predictions are ensembled via median across folds.

Assumptions

- `train.csv` contains `price` as the target and includes columns referenced by feature engineering where applicable.
- `test.csv` contains `ID` for submission joining.

Local Development

- Linting: add your preferred linter/formatter (e.g., ruff, black) and integrate in the Makefile.
- Testing: extend `tests/` with unit tests for preprocessing and modeling.
- Reproducibility: use the provided requirements and fix random seeds in training code when adding new models.

Troubleshooting

- Missing LightGBM: `pip install lightgbm`. On some platforms, you might need compiler tools. Alternatively, temporarily switch to scikit‑learn models.
- Mismatched columns at inference: ensure the same preprocessing steps and one‑hot categories are applied; use the provided encode‑and‑align utilities.

License

Provided as‑is for educational and project demonstration purposes.


