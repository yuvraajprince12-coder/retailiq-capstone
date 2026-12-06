"""Score customers with the exported model and write a prioritised retention list.

    python predict.py                      # scores data/processed/features_ml_ready.csv
    python predict.py --input my_features.csv --top 100
"""
from __future__ import annotations

import argparse

import joblib
import pandas as pd

from . import config as C


def score(features: pd.DataFrame, model_path=C.MODELS_DIR / "best_model.joblib") -> pd.DataFrame:
    model = joblib.load(model_path)
    out = features[["customer_id"]].copy()
    out["churn_probability"] = model.predict_proba(features[C.FEATURE_COLS])[:, 1].round(4)
    out["monetary_total"] = features["monetary_total"].round(2)
    out["recency_days"] = features["recency_days"]
    out["priority_score"] = (out["churn_probability"] * out["monetary_total"]).round(2)   # value at risk
    return out.sort_values("priority_score", ascending=False).reset_index(drop=True)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", default=str(C.PROCESSED_DIR / "features_ml_ready.csv"))
    ap.add_argument("--top", type=int, default=50)
    a = ap.parse_args(argv)
    df = score(pd.read_csv(a.input))
    path = C.REPORTS_DIR / "at_risk_customers.csv"
    df.head(a.top).to_csv(path, index=False)
    print(df.head(10).to_string(index=False))
    print(f"\nTop {a.top} saved to {path}")


if __name__ == "__main__":
    main()
