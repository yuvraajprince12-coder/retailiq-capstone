# RetailIQ - AI-Ready Data Engineering & Visualization Platform

**Capstone project** - Yuvraj (Roll no. 2601060092)

An end-to-end workflow that turns messy retail data into ML-ready datasets, dashboards and a deployable
customer-churn model. It combines **data acquisition, validation, cleaning, EDA, visualization, feature
engineering, reusable preprocessing pipelines and experiment tracking** in one reproducible repository.

> **Business problem.** An online retailer loses ~25% of its active customers within 60 days. Which customers
> are about to churn, why, and who should the retention team contact first?

## Results at a glance
| Item | Value |
|---|---|
| Raw data | 3,030 customer rows, 83,893 transaction rows (13 blocking data-quality checks failing) |
| After cleaning | 3,000 customers, 81,367 transactions (0 blocking checks failing) |
| Modelled customers | 2,879 (purchased before the 31-Oct-2025 cutoff) |
| 60-day churn rate | 24.9% |
| Best model | Random forest - test ROC-AUC **0.901**, PR-AUC 0.730, recall 0.755 |
| Unit tests | 21 passing |

## Architecture
```
 acquire -> validate -> clean -> re-validate (quality gate) -> EDA -> features -> preprocessing pipeline
                                                                                        |
                          dashboard.html <- experiment tracker <- model training <------+
```
![architecture](reports/figures/00_architecture.png)

## Repository layout
```
src/retailiq/
  config.py            paths, constants, feature schema
  data_acquisition.py  synthetic generator | REST API ingestion (retries) | CSV loader
  validation.py        rule-based quality checks -> JSON report
  cleaning.py          dedupe, date parsing, standardisation, outlier repair, imputation, audit counts
  features.py          point-in-time customer features, churn label, RFM segments
  preprocessing.py     reusable sklearn ColumnTransformer (impute, log, scale, one-hot)
  eda.py / viz.py      statistics, hypothesis tests and every chart
  tracking.py          lightweight experiment tracker (runs.jsonl / runs.csv)
  train.py             CV model selection, evaluation, permutation importance, model export
  dashboard.py         self-contained HTML dashboard
  predict.py           score customers -> prioritised retention list
  run_pipeline.py      orchestrator (CLI)
tests/                 21 unit tests (cleaning, validation, leakage, pipeline, tracking)
data/raw|processed|sample   raw CSVs, ML-ready data, small committed sample
models/                best_model.joblib, preprocessor.joblib, model_card.json
reports/               dashboard.html, figures/, data_quality_report.json, eda_summary.json, ...
experiments/           runs.jsonl, runs.csv (every training run, params, metrics, data fingerprint)
```

## How to run
```bash
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt

python run_pipeline.py                  # generate data + run everything (~30 s)
python run_pipeline.py --use-existing   # reuse data/raw/*.csv
python run_pipeline.py --customers my_customers.csv --transactions my_transactions.csv   # your own data
python predict.py --top 100             # prioritised at-risk customer list -> reports/at_risk_customers.csv
python -m unittest discover -s tests -t . -v            # run the 21 tests
```
Open `reports/dashboard.html` in a browser for the interactive-style dashboard.

### Using a real API instead of synthetic data
```python
from retailiq.data_acquisition import fetch_api
df = fetch_api("https://api.example.com/orders", params={"since": "2024-01-01"}, records_key="data")
```
Map the columns to the raw schema documented at the top of `data_acquisition.py` and pass the CSVs via `--customers/--transactions`.

## Design decisions
* **No leakage.** Features use only orders on or before the cutoff; the label uses only the following 60 days.
  A unit test tampers with future orders and proves the features do not change.
* **Quality gate.** The pipeline stops if any blocking validation rule still fails after cleaning.
  Remaining warnings (missing age, invalid email) are handled by imputation / flags downstream.
* **Reusable preprocessing.** One fitted `ColumnTransformer` handles missing values, skewed counts (log1p), scaling and
  unseen categories, and is saved with the model so training and inference are identical.
* **Reproducible experiments.** Each run stores parameters, CV and test metrics, duration and a hash of the data.
* **Privacy.** E-mail addresses are reduced to a validity flag and dropped.

## Data note
The data is **synthetic** (seeded, reproducible) so the project runs offline and is free of personal data. Real-world
quality problems (duplicates, mixed date formats, outliers, orphan keys, inconsistent labels, missing values) were
injected deliberately to demonstrate the cleaning and validation stages.
