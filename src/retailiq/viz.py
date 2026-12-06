"""All charts. Each function saves a PNG into reports/figures and returns its path."""
from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
from sklearn.metrics import ConfusionMatrixDisplay, precision_recall_curve, roc_curve

from . import config as C

TEAL, ORANGE, SLATE, GREY, RED = "#0f766e", "#ea580c", "#334155", "#94a3b8", "#dc2626"
sns.set_theme(style="whitegrid", context="notebook", rc={
    "axes.edgecolor": "#cbd5e1", "grid.color": "#e2e8f0", "axes.titleweight": "bold",
    "axes.titlesize": 12, "axes.labelcolor": SLATE, "text.color": SLATE, "figure.dpi": 110})


def _save(fig, name: str, out: Path = C.FIG_DIR) -> Path:
    out = Path(out); out.mkdir(parents=True, exist_ok=True)
    p = out / f"{name}.png"
    fig.savefig(p, dpi=150, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return p


# ---------------- panels (draw onto an axis; reused by standalone figs + dashboard) -------------
def p_monthly_revenue(ax, tx):
    m = tx[tx.is_return == 0].set_index("order_date")["net_revenue"].resample("MS").sum() / 1000
    ax.fill_between(m.index, m.values, color=TEAL, alpha=.15)
    ax.plot(m.index, m.values, color=TEAL, lw=2.2, marker="o", ms=4)
    ax.axvline(pd.Timestamp(C.CUTOFF), color=ORANGE, ls="--", lw=1.3)
    ax.text(pd.Timestamp(C.CUTOFF), m.max() * .98, " feature cutoff", color=ORANGE, fontsize=8, va="top", ha="right")
    ax.set(title="Monthly revenue (thousands)", xlabel="", ylabel="Revenue (k)")
    ax.xaxis.set_major_locator(mdates.MonthLocator(interval=3))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %y"))
    ax.tick_params(axis="x", labelsize=8)


def p_category(ax, tx):
    c = tx[tx.is_return == 0].groupby("product_category")["net_revenue"].sum().sort_values() / 1000
    ax.barh(c.index, c.values, color=TEAL)
    for i, v in enumerate(c.values):
        ax.text(v, i, f" {v:,.0f}k", va="center", fontsize=8)
    ax.set(title="Revenue by category", xlabel="Revenue (k)")
    ax.set_xlim(0, c.max() * 1.18)


def p_churn_recency(ax, f):
    bins = [-1, 14, 30, 60, 90, 180, 10_000]
    labels = ["0-14", "15-30", "31-60", "61-90", "91-180", "180+"]
    g = f.groupby(pd.cut(f.recency_days, bins, labels=labels), observed=True)[C.TARGET].agg(["mean", "size"])
    bars = ax.bar(g.index.astype(str), g["mean"] * 100, color=[TEAL if v < .25 else ORANGE for v in g["mean"]])
    for b, n in zip(bars, g["size"]):
        ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 1, f"n={n}", ha="center", fontsize=7, color=GREY)
    ax.set(title="Churn rate by days since last order", xlabel="Recency (days)", ylabel="Churn %", ylim=(0, 108))


def p_segments(ax, f):
    from .features import rfm_segments
    seg = rfm_segments(f)
    order = ["Champions", "Promising", "At Risk", "Hibernating"]
    g = f.groupby(seg)[C.TARGET].agg(["mean", "size"]).reindex(order)
    colors = [TEAL, "#14b8a6", ORANGE, RED]
    ax.bar(order, g["size"], color=colors)
    for i, (n, r) in enumerate(zip(g["size"], g["mean"])):
        ax.text(i, n + 15, f"{r*100:.0f}% churn", ha="center", fontsize=8)
    ax.set(title="RFM customer segments", ylabel="Customers")
    ax.tick_params(axis="x", labelsize=7, rotation=25)
    ax.set_ylim(0, g["size"].max() * 1.15)


# ---------------- standalone figures ----------------
def fig_monthly_revenue(tx):
    fig, ax = plt.subplots(figsize=(8, 3.6)); p_monthly_revenue(ax, tx); return _save(fig, "01_monthly_revenue")


def fig_category(tx):
    fig, ax = plt.subplots(figsize=(6.5, 3.8)); p_category(ax, tx); return _save(fig, "02_category_revenue")


def fig_order_value(tx):
    v = tx[(tx.is_return == 0)]["net_revenue"]
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.4))
    sns.histplot(v.clip(upper=v.quantile(.99)), bins=50, color=TEAL, ax=axes[0])
    axes[0].set(title="Order value distribution", xlabel="Net revenue per order line")
    sns.boxplot(data=tx[tx.is_return == 0], x="product_category", y="net_revenue", color="#99f6e4", fliersize=1.5, ax=axes[1])
    axes[1].set(title="Order value by category (outliers repaired)", xlabel="", ylabel="")
    axes[1].tick_params(axis="x", rotation=40)
    return _save(fig, "03_order_value")


def fig_churn_recency(f):
    fig, ax = plt.subplots(figsize=(6.5, 3.6)); p_churn_recency(ax, f); return _save(fig, "04_churn_by_recency")


def fig_churn_channel(f):
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.4))
    g = f.groupby("acquisition_channel")[C.TARGET].mean().sort_values() * 100
    axes[0].barh(g.index, g.values, color=TEAL); axes[0].set(title="Churn % by acquisition channel", xlabel="Churn %")
    g2 = f.groupby("loyalty_member")[C.TARGET].mean() * 100
    axes[1].bar(["Non-member", "Loyalty member"], g2.values, color=[ORANGE, TEAL])
    axes[1].set(title="Churn % by loyalty membership", ylabel="Churn %")
    for i, v in enumerate(g2.values): axes[1].text(i, v + .5, f"{v:.1f}%", ha="center")
    return _save(fig, "05_churn_segments")


def fig_correlation(f):
    cols = [c for c in C.SKEWED + C.NUMERIC + C.BINARY] + [C.TARGET]
    corr = f[cols].corr(numeric_only=True)
    fig, ax = plt.subplots(figsize=(9.5, 7.5))
    sns.heatmap(corr, cmap="RdBu_r", center=0, vmin=-1, vmax=1, linewidths=.3, ax=ax, cbar_kws={"shrink": .7},
                annot=False)
    ax.set_title("Feature correlation matrix (incl. churn label)")
    return _save(fig, "06_correlation")


def fig_cohort(tx):
    b = tx[(tx.is_return == 0)].copy()
    b["month"] = b["order_date"].dt.to_period("M")
    first = b.groupby("customer_id")["month"].transform("min")
    b["k"] = (b["month"] - first).apply(lambda x: x.n)
    b["cohort"] = first
    sizes = b.groupby("cohort")["customer_id"].nunique()
    act = b.groupby(["cohort", "k"])["customer_id"].nunique().unstack()
    ret = act.div(sizes, axis=0) * 100
    ret = ret.loc["2024-02":"2025-01", 0:11]
    fig, ax = plt.subplots(figsize=(9, 4.6))
    sns.heatmap(ret, annot=True, fmt=".0f", cmap="YlGnBu", vmin=40, vmax=85, cbar_kws={"label": "% still buying"}, ax=ax, annot_kws={"size": 7})
    ax.set(title="Cohort retention by first-purchase month", xlabel="Months since first purchase", ylabel="Cohort")
    return _save(fig, "07_cohort_retention")


def fig_segments(f):
    fig, ax = plt.subplots(figsize=(6, 3.6)); p_segments(ax, f); return _save(fig, "08_rfm_segments")


def fig_data_quality(raw_summary: dict, clean_summary: dict):
    r = pd.DataFrame(raw_summary["checks"]).set_index(["table", "name"])["failed"]
    c = pd.DataFrame(clean_summary["checks"]).set_index(["table", "name"])["failed"].reindex(r.index)
    d = pd.DataFrame({"Raw": r, "Cleaned": c}).reset_index()
    d["label"] = d["name"].str.replace("_", " ")
    d = d[d.Raw > 0].sort_values("Raw")
    fig, ax = plt.subplots(figsize=(8.5, 4.8))
    y = np.arange(len(d))
    ax.barh(y + .2, d["Raw"], .4, color=ORANGE, label="Raw")
    ax.barh(y - .2, d["Cleaned"], .4, color=TEAL, label="After cleaning")
    ax.set_yticks(y, d["label"]); ax.set_xscale("symlog"); ax.legend(loc="lower right")
    ax.set(title="Validation failures before vs after cleaning (log scale)", xlabel="Failing rows")
    return _save(fig, "09_data_quality")


def fig_model_curves(res):
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    pal = {"logistic_regression": GREY, "random_forest": TEAL, "hist_gradient_boosting": ORANGE}
    y = res["y_test"]
    for k, p in res["proba"].items():
        if k == "baseline_prior": continue
        fpr, tpr, _ = roc_curve(y, p); pr, rc, _ = precision_recall_curve(y, p)
        axes[0].plot(fpr, tpr, color=pal[k], lw=2, label=f"{k} ({res['results'][k]['roc_auc']:.3f})")
        axes[1].plot(rc, pr, color=pal[k], lw=2, label=k)
    axes[0].plot([0, 1], [0, 1], "--", color="#cbd5e1"); axes[0].legend(fontsize=8, loc="lower right")
    axes[0].set(title="ROC curves (test set)", xlabel="False positive rate", ylabel="True positive rate")
    axes[1].axhline(y.mean(), ls="--", color="#cbd5e1"); axes[1].legend(fontsize=8)
    axes[1].set(title="Precision-recall curves", xlabel="Recall", ylabel="Precision")
    return _save(fig, "10_model_curves")


def fig_model_eval(res):
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.2), gridspec_kw={"width_ratios": [1, 1.5]})
    pred = (res["proba"][res["best"]] >= .5).astype(int)
    ConfusionMatrixDisplay.from_predictions(res["y_test"], pred, display_labels=["Retained", "Churned"],
                                            cmap="Blues", colorbar=False, ax=axes[0])
    axes[0].set_title(f"Confusion matrix - {res['best']}"); axes[0].grid(False)
    imp = res["importance"].head(10).iloc[::-1]
    axes[1].barh(imp["feature"], imp["importance"], xerr=imp["std"], color=TEAL, ecolor=GREY)
    axes[1].set(title="Permutation importance (drop in ROC-AUC)", xlabel="Importance")
    return _save(fig, "11_model_evaluation")


def fig_architecture():
    fig, ax = plt.subplots(figsize=(11, 3.6)); ax.axis("off"); ax.set_xlim(0, 11); ax.set_ylim(0, 3.6)
    steps = [("1 Acquire", "synthetic gen\nREST API / CSV"), ("2 Validate", "14+ rule checks\nJSON report"),
             ("3 Clean", "dedupe, parse,\nimpute, standardise"), ("4 EDA", "stats tests,\n9 charts"),
             ("5 Features", "RFM, trends, gaps\npoint-in-time"), ("6 Pipeline", "ColumnTransformer\njoblib export"),
             ("7 Track + Train", "3 models + baseline\nrun registry"), ("8 Dashboard", "HTML + PNG\ninsights")]
    w, gap = 1.2, 0.2
    for i, (t, s) in enumerate(steps):
        x = 0.15 + i * (w + gap)
        col = TEAL if i % 2 == 0 else "#115e59"
        ax.add_patch(FancyBboxPatch((x, 1.2), w, 1.5, boxstyle="round,pad=0.03,rounding_size=0.12", fc=col, ec="none"))
        ax.text(x + w / 2, 2.35, t, ha="center", va="center", color="white", fontsize=9, fontweight="bold")
        ax.text(x + w / 2, 1.7, s, ha="center", va="center", color="#ccfbf1", fontsize=7)
        if i < len(steps) - 1:
            ax.add_patch(FancyArrowPatch((x + w + .02, 1.95), (x + w + gap - .02, 1.95), arrowstyle="-|>", mutation_scale=9, color=ORANGE))
    ax.text(5.5, .55, "Quality gates (validate -> clean -> re-validate)  |  every run logged to experiments/runs.jsonl  |  all steps unit-tested",
            ha="center", fontsize=8.5, color=SLATE)
    ax.text(5.5, 3.3, "RetailIQ pipeline architecture", ha="center", fontsize=13, fontweight="bold")
    return _save(fig, "00_architecture")


def fig_dashboard(tx, f, res):
    fig = plt.figure(figsize=(14, 9.2), facecolor="#f8fafc")
    gs = fig.add_gridspec(3, 4, height_ratios=[.32, 1.6, 1.6], hspace=.6, wspace=.45)
    buys = tx[tx.is_return == 0]
    kpis = [("Revenue", f"{buys.net_revenue.sum()/1e6:.2f}M"), ("Orders", f"{buys.order_id.nunique():,}"),
            ("Customers", f"{f.shape[0]:,}"), ("Avg order value", f"{buys.net_revenue.mean():.0f}"),
            ("Churn rate (60d)", f"{f[C.TARGET].mean()*100:.1f}%"), ("Best model AUC", f"{res['results'][res['best']]['roc_auc']:.3f}")]
    ax = fig.add_subplot(gs[0, :]); ax.axis("off"); ax.set_xlim(0, 6); ax.set_ylim(0, 1)
    for i, (k, v) in enumerate(kpis):
        ax.add_patch(FancyBboxPatch((i + .05, .05), .9, .9, boxstyle="round,pad=0.01,rounding_size=0.06", fc="white", ec="#e2e8f0"))
        ax.text(i + .5, .62, v, ha="center", va="center", fontsize=17, fontweight="bold", color=TEAL if i < 5 else ORANGE)
        ax.text(i + .5, .25, k, ha="center", va="center", fontsize=8.5, color=GREY)
    p_monthly_revenue(fig.add_subplot(gs[1, :2]), tx)
    p_category(fig.add_subplot(gs[1, 2:]), tx)
    p_churn_recency(fig.add_subplot(gs[2, :2]), f)
    imp = res["importance"].head(7).iloc[::-1]
    a = fig.add_subplot(gs[2, 2]); a.barh(imp["feature"], imp["importance"], color=TEAL); a.set_title("Top churn drivers"); a.tick_params(labelsize=7)
    p_segments(fig.add_subplot(gs[2, 3]), f)
    fig.suptitle("RetailIQ - Customer Churn Dashboard", fontsize=16, fontweight="bold", x=.06, ha="left", y=.97)
    return _save(fig, "12_dashboard_overview")
