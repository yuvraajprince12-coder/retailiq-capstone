"""Exploratory data analysis: summary statistics, hypothesis tests and all EDA charts."""
from __future__ import annotations

import pandas as pd
from scipy import stats

from . import config as C
from . import viz


def summarize(tx: pd.DataFrame, f: pd.DataFrame) -> dict:
    buys = tx[tx.is_return == 0]
    churn, keep = f[f[C.TARGET] == 1], f[f[C.TARGET] == 0]
    tests = {}
    for col in ("recency_days", "orders_last_90", "frequency", "avg_order_value", "order_trend"):
        u = stats.mannwhitneyu(churn[col].dropna(), keep[col].dropna())
        tests[col] = {"churn_median": float(churn[col].median()), "retained_median": float(keep[col].median()),
                      "mannwhitney_p": float(u.pvalue)}
    chi = {}
    for col in ("acquisition_channel", "loyalty_member", "country"):
        _, p, _, _ = stats.chi2_contingency(pd.crosstab(f[col], f[C.TARGET]))
        chi[col] = {"chi2_p": float(p)}
    return {
        "n_orders": int(buys.order_id.nunique()), "n_customers_modelled": int(len(f)),
        "revenue_total": float(buys.net_revenue.sum()), "aov": float(buys.net_revenue.mean()),
        "return_rate_pct": float(tx.is_return.mean() * 100), "churn_rate_pct": float(f[C.TARGET].mean() * 100),
        "revenue_by_category": buys.groupby("product_category")["net_revenue"].sum().round(0).to_dict(),
        "churn_by_channel_pct": (f.groupby("acquisition_channel")[C.TARGET].mean() * 100).round(1).to_dict(),
        "mannwhitney_tests": tests, "chi_square_tests": chi,
        "missing_after_features": f[C.FEATURE_COLS].isna().sum()[lambda s: s > 0].to_dict(),
    }


def run_eda(tx: pd.DataFrame, f: pd.DataFrame) -> tuple[dict, dict]:
    figs = {"monthly_revenue": viz.fig_monthly_revenue(tx), "category": viz.fig_category(tx),
            "order_value": viz.fig_order_value(tx), "churn_recency": viz.fig_churn_recency(f),
            "churn_segments": viz.fig_churn_channel(f), "correlation": viz.fig_correlation(f),
            "cohort": viz.fig_cohort(tx), "rfm": viz.fig_segments(f)}
    return summarize(tx, f), figs
