"""Feature engineering: customer-level, point-in-time-correct features and the churn label.

Leakage guard: features only use orders with ``order_date <= cutoff``; the label only uses
orders in ``(cutoff, cutoff + horizon]``.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import config as C


def _mode(s: pd.Series):
    m = s.mode()
    return m.iloc[0] if len(m) else np.nan


def build_features(tx: pd.DataFrame, customers: pd.DataFrame, cutoff: str = C.CUTOFF,
                   horizon_days: int = C.HORIZON_DAYS) -> pd.DataFrame:
    cutoff = pd.Timestamp(cutoff)
    end = cutoff + pd.Timedelta(days=horizon_days)

    hist = tx[tx["order_date"] <= cutoff]
    buys = hist[hist["is_return"] == 0]
    future = tx[(tx["order_date"] > cutoff) & (tx["order_date"] <= end) & (tx["is_return"] == 0)]

    g = buys.groupby("customer_id")
    f = g.agg(frequency=("order_id", "nunique"), monetary_total=("net_revenue", "sum"),
              avg_order_value=("net_revenue", "mean"), first_order=("order_date", "min"),
              last_order=("order_date", "max"), n_categories=("product_category", "nunique"),
              avg_discount=("discount_pct", "mean"), avg_quantity=("quantity", "mean"))
    f["recency_days"] = (cutoff - f["last_order"]).dt.days
    f["tenure_days"] = (cutoff - f["first_order"]).dt.days

    def window(lo: int, hi: int) -> pd.Series:
        m = (buys["order_date"] > cutoff - pd.Timedelta(days=hi)) & (buys["order_date"] <= cutoff - pd.Timedelta(days=lo))
        return buys[m].groupby("customer_id").size().reindex(f.index, fill_value=0)

    f["orders_last_30"], f["orders_last_90"], f["orders_prior_90"] = window(0, 30), window(0, 90), window(90, 180)
    f["order_trend"] = (f["orders_last_90"] + 1) / (f["orders_prior_90"] + 1)

    b = buys.sort_values(["customer_id", "order_date"])
    gaps = b.groupby("customer_id")["order_date"].diff().dt.days
    gstat = gaps.groupby(b["customer_id"]).agg(avg_gap_days="mean", std_gap_days="std")
    f = f.join(gstat)
    f["recency_vs_gap"] = f["recency_days"] / f["avg_gap_days"].replace(0, np.nan)

    f["return_rate"] = hist.groupby("customer_id")["is_return"].mean().reindex(f.index).fillna(0)

    cat_counts = buys.groupby(["customer_id", "product_category"]).size().unstack(fill_value=0)
    f["top_category"] = cat_counts.idxmax(axis=1)
    f["top_category_share"] = cat_counts.max(axis=1) / cat_counts.sum(axis=1)
    f["top_payment"] = g["payment_method"].agg(_mode)
    f["top_device"] = g["device"].agg(_mode)

    f = f.reset_index().merge(customers, on="customer_id", how="left")
    f["account_age_days"] = (cutoff - f["signup_date"]).dt.days
    f[C.TARGET] = (~f["customer_id"].isin(future["customer_id"])).astype(int)

    cols = ["customer_id"] + C.FEATURE_COLS + [C.TARGET]
    extra = [c for c in ("last_order", "first_order", "signup_date") if c in f.columns]
    return f[cols + extra].reset_index(drop=True)


def rfm_segments(f: pd.DataFrame) -> pd.Series:
    """Classic RFM quartile scoring -> business-friendly segment names."""
    r = pd.qcut(f["recency_days"].rank(method="first", ascending=False), 4, labels=[1, 2, 3, 4]).astype(int)
    fr = pd.qcut(f["frequency"].rank(method="first"), 4, labels=[1, 2, 3, 4]).astype(int)
    m = pd.qcut(f["monetary_total"].rank(method="first"), 4, labels=[1, 2, 3, 4]).astype(int)
    score = (fr + m) / 2
    seg = np.select(
        [(r >= 3) & (score >= 3), (r >= 3) & (score < 3), (r <= 2) & (score >= 3)],
        ["Champions", "Promising", "At Risk"], default="Hibernating")
    return pd.Series(seg, index=f.index, name="segment")
