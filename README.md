# 🛡️ Network Intrusion Detection System - NSL-KDD

Data Mining mini-project 2026/2027 - **Track A: supervised classification**.
Detect malicious network connections (binary: normal / attack) and identify the attack family
(multiclass: Normal, DoS, Probe, R2L, U2R) with **classical machine-learning algorithms only**.

> 🚧 Work in progress (week plan in progress). Final results, installation guide and report will be
> added on day 7. Team rules: see [CONTRIBUTING.md](CONTRIBUTING.md).

## Dataset
NSL-KDD (Tavallaee et al., 2009): `data/raw/KDDTrain+.txt` (125,973 records) and
`data/raw/KDDTest+.txt` (22,544 records), 41 features. See [data/README.md](data/README.md).

## Repository structure (target)
```
data/raw/            raw NSL-KDD files (versioned, < 20 MB)
notebooks/           01 validation · 02 EDA · 03 statistics · 04 preprocessing · 05 tuning · 06 evaluation
src/                 reusable package (data, preprocessing, statistics, models, training, evaluation, inference)
src/app.py           Streamlit application (pages in src/app_pages/)
models/              exported final pipelines (+ metadata.json)
results/             tables and figures produced by the notebooks
tests/               pytest suite (run in GitHub Actions)
docs/                scientific report (docs/Rapport_MiniProject.pdf) and LaTeX sources
```

## Role matrix
| Member | GitHub | Role | Main files |
|---|---|---|---|
| P1 - ... | @... | Data engineering & preprocessing | `src/constants.py`, `src/data_loader.py`, `src/validation.py`, `src/preprocessing.py`, notebooks 01, 04 |
| P2 - ... | @... | EDA & interactive dashboard | `src/eda.py`, `src/visualization.py`, notebook 02, `src/app_pages/eda_dashboard.py` |
| P3 - ... | @... | Statistical analysis | `src/statistics.py`, notebook 03, `src/app_pages/statistics_page.py` |
| P4 - ... | @... | Models & hyper-parameter optimisation | `src/models.py`, `src/train.py`, notebook 05, CI |
| P5 - ... | @... | Evaluation, explainability, model export | `src/evaluate.py`, `src/explainability.py`, `src/export_model.py`, notebook 06, `src/app_pages/model_performance.py` |
| P6 - ... | @... | App architecture, inference, QA, docs | `src/app.py`, `src/inference.py`, `src/app_pages/{home,prediction}.py`, `tests/test_app_smoke.py`, README, report assembly |
