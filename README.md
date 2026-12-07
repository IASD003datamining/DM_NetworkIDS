# 🛡️ Network Intrusion Detection System — NSL-KDD

![tests](https://github.com/IASD003datamining/DM_NetworkIDS/actions/workflows/tests.yml/badge.svg)

Data Mining mini-project 2026/2027 — **Track A: supervised classification** — team PROJ-IASD03.

Each record of the NSL-KDD dataset describes one network connection with 41 features. The project
builds **classical machine-learning classifiers** (no deep learning, no LLM) that decide:

1. **Binary task** — is the connection *normal* or an *attack*?
2. **Multiclass task** — Normal, **DoS**, **Probe**, **R2L** (remote-to-local) or **U2R** (user-to-root)?

The trained pipelines are served in an interactive **Streamlit** application.

📄 Scientific report: `docs/Rapport_de_mini_projet_en_Data_Mining.pdf.pdf` — LaTeX sources in [`docs/chapters/`](docs/report/).

---

## 1. Installation

```bash
git clone https://github.com/IASD003datamining/DM_NetworkIDS.git
cd DM_NetworkIDS
python -m venv .venv
source .venv/bin/activate            # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python -m pytest -q                  # the whole test suite must pass
```

Python 3.11 – 3.13. The raw data and the exported models are versioned in the repository: nothing to download.

> Always run commands from the repository root (`python -m src.train`, not `python src/train.py`),
> so that the `src` package can be imported.

## 2. Run the application

```bash
streamlit run src/app.py
```

| Page | Content |
|---|---|
| 🏠 Overview | key figures of the dataset, processing pipeline, deployed models and their scores |
| 📊 EDA dashboard | filters (train/test split, attack category, protocol, service) + class distribution, descriptive statistics, missing values, numeric distributions, categorical frequencies, correlation matrix, bivariate scatter plot |
| 🧪 Statistical tests | Mann-Whitney U, Kruskal-Wallis + post-hoc, chi-square (with Cochran validity check), Shapiro-Wilk, Spearman — recomputed live on the filtered data |
| 🏆 Model performance | multi-criteria comparison, cross-validation vs test, ROC curves, confusion matrices, per-class reports, tuning results, permutation importance, McNemar tests |
| 🔎 Real-time prediction | dynamic form with presets and adjustable alert threshold; batch CSV scoring with downloadable predictions |

The application never retrains a model: it loads the exported pipelines from `models/`.

## 3. Reproduce the results

| Step | Command / notebook | Output |
|---|---|---|
| Data validation | `notebooks/01_data_validation.ipynb` | `results/preprocessing/` |
| Exploratory analysis | `notebooks/02_eda.ipynb` | `results/eda/` |
| Statistical tests | `notebooks/03_statistical_tests.ipynb` | `results/statistique/` |
| Preprocessing | `notebooks/04_preprocessing.ipynb` | `results/preprocessing/` |
| Hyper-parameter search (≈ 1 h 30 on 2 cores) | `python -m src.train --task binary` then `--task category` | `results/models/<task>/tuning*` |
| Refit with the selected parameters (minutes) | `python -m src.train --task <task> --refit-only` | `results/models/<task>/fitted/` |
| Validation curves | `notebooks/05_model_tuning.ipynb` | `results/models/figures/` |
| Evaluation on KDDTest+ | `python -m src.evaluate --task <task>` or `notebooks/06_evaluation.ipynb` | `results/models/<task>/evaluation/` |
| Export for the application | `python -m src.export_model` | `models/*.joblib`, `models/metadata.json` |

Random seed 42 everywhere. The official test file KDDTest+ is used only by `src/evaluate.py`.

## 4. Methodology

* **Data** — NSL-KDD (Tavallaee et al., 2009): `data/raw/KDDTrain+.txt` (125,973 records) for training and
  `data/raw/KDDTest+.txt` (22,544 records) as the official held-out test set; 41 features
  (38 numeric, 3 categorical). The course requirement (≥ 10,000 raw records, ≥ 10 attributes) is met.
  The files have no header row and are read with `header=None`.
* **Preprocessing** — a single scikit-learn `ColumnTransformer` placed inside every model `Pipeline`:
  median / mode imputation, `log1p` on the heavily skewed volume features, Z-score scaling
  (Min-Max for Multinomial NB), one-hot encoding with unknown-category handling, removal of the constant
  `num_outbound_cmds`. Because it is refitted on the training folds only, there is no data leakage.
  Outliers are kept: they are frequently the attack itself.
* **Statistics** — normality is rejected for every feature (Shapiro-Wilk), so rank-based tests are used:
  Mann-Whitney U (normal vs attack) and Kruskal-Wallis with post-hoc (5 categories), Holm-corrected;
  chi-square tests of independence with Cramér's V and an explicit Cochran validity check; Spearman correlations.
* **Models** — Zero-R baseline, K-Nearest Neighbors, CART decision tree, Random Forest, Gaussian and
  Multinomial (Laplace) Naive Bayes, SVM (linear / RBF / polynomial kernels).
* **Optimisation** — `GridSearchCV` with **stratified 5-fold cross-validation** on KDDTrain+, refit on
  **macro-F1** because R2L and U2R are rare classes. KNN and SVM are tuned on a stratified 10,000-row
  subsample, then refitted on the full training set.
* **Model selection** — on the cross-validation score only, *before* looking at the test set.
* **Evaluation** — accuracy, balanced accuracy, precision / recall / F1 (macro and weighted), ROC-AUC,
  PR-AUC, false-positive and false-negative rates, inference time, confusion matrices, per-class reports,
  McNemar tests between models, permutation importance.

## 5. Key results (KDDTest+)

KDDTest+ contains **17 attack types never seen in training** (16.6 % of its records): it measures the
generalisation to novel attacks, so test scores are much lower than cross-validation scores.

**Binary task (normal / attack)**

| Model | CV macro-F1 | Test accuracy | Test macro-F1 | Test ROC-AUC | False-alarm rate | Missed-attack rate |
|---|---:|---:|---:|---:|---:|---:|
| Random Forest ⭐ | 0.9989 | 0.7665 | 0.7653 | **0.9646** | 0.0274 | 0.3895 |
| Decision Tree (CART) | 0.9985 | 0.7894 | 0.7890 | 0.8109 | 0.0337 | 0.3445 |
| K-Nearest Neighbors | 0.9954 | 0.7999 | **0.7996** | 0.8206 | 0.0296 | 0.3292 |
| SVM | 0.9947 | 0.7550 | 0.7533 | 0.8912 | 0.0278 | 0.4093 |
| Gaussian Naive Bayes | 0.9600 | 0.7998 | **0.7996** | 0.8241 | 0.0296 | 0.3293 |
| Multinomial Naive Bayes | 0.9185 | 0.7517 | 0.7498 | 0.9345 | 0.0266 | 0.4161 |
| Zero-R (baseline) | 0.3484 | 0.4308 | 0.3011 | 0.5000 | 0.0000 | 1.0000 |

**Multiclass task (Normal, DoS, Probe, R2L, U2R)**

| Model | CV macro-F1 | Test accuracy | Test macro-F1 | Test ROC-AUC | Recall R2L | Recall U2R |
|---|---:|---:|---:|---:|---:|---:|
| Random Forest ⭐ | 0.9400 | 0.7454 | 0.5225 | **0.9499** | 0.068 | 0.090 |
| Decision Tree (CART) | 0.9194 | 0.7594 | 0.5590 | 0.7275 | 0.055 | 0.209 |
| SVM | 0.8213 | 0.7401 | 0.5527 | 0.8717 | 0.050 | 0.239 |
| K-Nearest Neighbors | 0.8190 | 0.7614 | **0.5849** | 0.7378 | 0.063 | 0.269 |
| Multinomial Naive Bayes | 0.6435 | 0.6671 | 0.5763 | 0.9051 | 0.257 | 0.493 |
| Gaussian Naive Bayes | 0.5907 | 0.6694 | 0.5249 | 0.8322 | **0.452** | **0.657** |
| Zero-R (baseline) | 0.1393 | 0.4308 | 0.1204 | 0.5000 | 0.000 | 0.000 |

⭐ deployed model (best cross-validation macro-F1). **Bold** = best test value.

* The deployed Random Forest detects **76.9 %** of the attacks whose type appears in training, but only
  **22.7 %** of the novel attack types.
* It ranks connections very well (ROC-AUC 0.965) but misses 39 % of attacks at the default 0.5 threshold,
  with 2.7 % false alarms: the application lets the analyst lower the alert threshold.
* The cross-validation ranking does not survive the distribution shift: Gaussian Naive Bayes, last in CV,
  obtains the best recall on the rare R2L and U2R classes of KDDTest+.

## 6. Repository structure

```
data/raw/          NSL-KDD files (KDDTrain+, KDDTest+, 20 % subset)
notebooks/         01 validation · 02 EDA · 03 statistical tests · 04 preprocessing · 05 tuning · 06 evaluation
src/               constants · data_loader · validation · preprocessing · eda · visualization · statistics
                   models · train · evaluate · explainability · export_model · inference
src/app.py         Streamlit entry point; one module per page in src/app_pages/
models/            exported pipelines + metadata.json
results/           tables and figures produced by the notebooks and scripts
tests/             pytest suite, run by GitHub Actions on every push
docs/              scientific report (PDF) and its LaTeX sources (docs/report/)
```

## 7. Team

Team **PROJ-IASD03** (6 members). Individual contributions are visible in the Git history
(*Insights → Contributors*); the responsibilities of each member are listed in the appendix of the report.

📄 **Full Project Report:** [Download the PDF Report](docs/Rapport_de_mini_projet_en_Data_Mining.pdf)

Working rules: [CONTRIBUTING.md](CONTRIBUTING.md).

## 8. References

* M. Tavallaee, E. Bagheri, W. Lu, A. A. Ghorbani, *A Detailed Analysis of the KDD CUP 99 Data Set*, IEEE CISDA, 2009.
* F. Pedregosa et al., *Scikit-learn: Machine Learning in Python*, JMLR 12, 2011.
* T. G. Dietterich, *Approximate Statistical Tests for Comparing Supervised Classification Learning Algorithms*, Neural Computation, 1998.
