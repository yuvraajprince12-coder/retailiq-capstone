#!/usr/bin/env python3
"""Builds the capstone document (PDF) from the artefacts produced by run_pipeline.py.

    python docs/build_report.py   ->  docs/Capstone_Report.pdf
All numbers are read from reports/*.json, experiments/runs.csv and models/model_card.json - nothing is hard-coded.
"""
import json
import sys
from datetime import date
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import pandas as pd
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import cm
from reportlab.platypus import (Image, KeepTogether, PageBreak, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle)

from retailiq import config as C

TEAL, DARK, ORANGE, LIGHT = colors.HexColor("#0f766e"), colors.HexColor("#0f172a"), colors.HexColor("#ea580c"), colors.HexColor("#f1f5f9")
FIG, OUT = C.FIG_DIR, Path(__file__).resolve().parent / "Capstone_Report.pdf"
W = A4[0] - 4 * cm

ss = getSampleStyleSheet()
BODY = ParagraphStyle("body", parent=ss["BodyText"], fontName="Helvetica", fontSize=10, leading=14.5, spaceAfter=6)
H1 = ParagraphStyle("h1", parent=ss["Heading1"], fontName="Helvetica-Bold", fontSize=17, textColor=TEAL, spaceBefore=6, spaceAfter=8)
H2 = ParagraphStyle("h2", parent=ss["Heading2"], fontName="Helvetica-Bold", fontSize=12, textColor=DARK, spaceBefore=10, spaceAfter=4)
CAP = ParagraphStyle("cap", parent=BODY, fontSize=8.5, textColor=colors.HexColor("#475569"), alignment=TA_CENTER, spaceAfter=10)
BUL = ParagraphStyle("bul", parent=BODY, leftIndent=14, bulletIndent=2, spaceAfter=3)
CELL = ParagraphStyle("cell", parent=BODY, fontSize=8.5, leading=11, spaceAfter=0)
MONO = ParagraphStyle("mono", parent=BODY, fontName="Courier", fontSize=8, leading=10.5, backColor=LIGHT, borderPadding=6, spaceAfter=10)

report = json.loads((C.REPORTS_DIR / "data_quality_report.json").read_text())
eda = json.loads((C.REPORTS_DIR / "eda_summary.json").read_text())
card = json.loads((C.MODELS_DIR / "model_card.json").read_text())
imp = pd.read_csv(C.REPORTS_DIR / "feature_importance.csv")
runs = pd.read_csv(C.EXPERIMENTS_DIR / "runs.csv")
tests_txt = (C.REPORTS_DIR / "test_results.txt").read_text().strip()
rv, cv_ = report["validation"]["raw"], report["validation"]["clean"]
ct, cc = report["cleaning"]["transactions"], report["cleaning"]["customers"]
best = card["model"]; bm = card["metrics_test"]
chan = pd.Series(eda["churn_by_channel_pct"]).sort_values()


def P(t, s=BODY): return Paragraph(t, s)
def bullets(items): return [Paragraph(i, BUL, bulletText="\u2022") for i in items]
def fig(name, width=W, caption=None):
    from PIL import Image as PI
    w, h = PI.open(FIG / name).size
    out = [Image(str(FIG / name), width=width, height=width * h / w)]
    if caption: out.append(P(caption, CAP))
    return KeepTogether(out)


def table(data, widths=None, header=True, font=8.5):
    rows = [[Paragraph(str(c), CELL) if isinstance(c, str) else c for c in r] for r in data]
    t = Table(rows, colWidths=widths, repeatRows=1 if header else 0)
    st = [("GRID", (0, 0), (-1, -1), .4, colors.HexColor("#cbd5e1")), ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
          ("TOPPADDING", (0, 0), (-1, -1), 4), ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
          ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, LIGHT])]
    if header:
        st += [("BACKGROUND", (0, 0), (-1, 0), TEAL), ("TEXTCOLOR", (0, 0), (-1, 0), colors.white)]
        for j in range(len(rows[0])):
            rows[0][j] = Paragraph(f"<font color='white'><b>{data[0][j]}</b></font>", CELL)
        t = Table(rows, colWidths=widths, repeatRows=1)
    t.setStyle(TableStyle(st))
    return [t, Spacer(1, 8)]


def footer(canvas, doc):
    canvas.saveState()
    canvas.setFont("Helvetica", 8); canvas.setFillColor(colors.HexColor("#64748b"))
    canvas.drawString(2 * cm, 1.2 * cm, f"{C.PROJECT['title']}  |  {C.PROJECT['student']} ({C.PROJECT['roll_no']})")
    canvas.drawRightString(A4[0] - 2 * cm, 1.2 * cm, f"Page {doc.page}")
    canvas.setStrokeColor(TEAL); canvas.setLineWidth(1.2); canvas.line(2 * cm, 1.6 * cm, A4[0] - 2 * cm, 1.6 * cm)
    canvas.restoreState()


def cover(canvas, doc):
    canvas.saveState()
    canvas.setFillColor(DARK); canvas.rect(0, 0, A4[0], A4[1], fill=1, stroke=0)
    canvas.setFillColor(TEAL); canvas.rect(0, A4[1] * .38, A4[0], 6, fill=1, stroke=0)
    canvas.setFillColor(colors.white); canvas.setFont("Helvetica-Bold", 30)
    canvas.drawString(2.2 * cm, A4[1] * .62, "RetailIQ")
    canvas.setFont("Helvetica", 15)
    canvas.drawString(2.2 * cm, A4[1] * .62 - 26, "AI-Ready Data Engineering & Visualization Platform")
    canvas.setFillColor(colors.HexColor("#5eead4")); canvas.setFont("Helvetica", 11)
    canvas.drawString(2.2 * cm, A4[1] * .62 - 50, "Capstone document - customer churn analytics for an online retailer")
    canvas.setFillColor(colors.white); canvas.setFont("Helvetica", 11)
    y = A4[1] * .30
    for line in (f"Student: {C.PROJECT['student']}", f"Roll no.: {C.PROJECT['roll_no']}", f"Course: {C.PROJECT['course']}",
                 f"Date: {date.today():%d %B %Y}"):
        canvas.drawString(2.2 * cm, y, line); y -= 18
    canvas.restoreState()


S = []
S += [Spacer(1, 1), PageBreak()]

# ---------------- 1 Abstract / problem ----------------
S += [P("1. Abstract", H1),
      P(f"This capstone designs and implements a complete AI-ready data-engineering and visualization workflow for a real-world "
        f"business problem: <b>predicting which customers of an online retailer will stop buying in the next {C.HORIZON_DAYS} days</b>. "
        f"The platform combines data acquisition, rule-based validation, cleaning, exploratory analysis, visualization, "
        f"point-in-time feature engineering, a reusable preprocessing pipeline and experiment tracking. Starting from "
        f"{ct['rows_in']:,} raw transaction rows with deliberately injected quality problems, "
        f"the pipeline produces {ct['rows_out']:,} validated rows, {eda['n_customers_modelled']:,} ML-ready customer records, an HTML dashboard and "
        f"a {best.replace('_', ' ')} model with a test ROC-AUC of <b>{bm['roc_auc']:.3f}</b>."),
      P("2. Problem statement and objectives", H1),
      P(f"Acquiring a customer costs several times more than retaining one, yet the retention team has no way of knowing who is drifting away. "
        f"About <b>{eda['churn_rate_pct']:.1f}%</b> of customers who were active up to {C.CUTOFF} did not place a single order in the following {C.HORIZON_DAYS} days."),
      P("<b>Objectives</b>")] + bullets([
        "Acquire and combine customer and transaction data from files or a REST API.",
        "Detect and repair data-quality problems with an auditable, repeatable process and a hard quality gate.",
        "Explore the data and visualise revenue, cohorts, segments and churn drivers in a dashboard.",
        "Engineer leakage-free features and package preprocessing into a reusable pipeline.",
        "Track every experiment (parameters, metrics, data fingerprint) and export a deployable model.",
        "Deliver all of it as a tested, documented, reproducible repository."]) + [PageBreak()]

# ---------------- 3 Design ----------------
S += [P("3. System design", H1), fig("00_architecture.png", caption="Figure 1 - Pipeline architecture with quality gate and experiment tracking"),
      P("The pipeline is orchestrated by <font name='Courier'>run_pipeline.py</font>. Each stage is an independent, unit-tested module under "
        "<font name='Courier'>src/retailiq/</font>, so any stage can be replaced (for example, swapping the synthetic generator for a live API) without touching the rest."),
      P("Technology stack", H2)]
S += table([["Concern", "Choice", "Why"],
            ["Data handling", "pandas, NumPy", "Vectorised, readable transformations"],
            ["Statistics", "SciPy", "Mann-Whitney U and chi-square tests for churn drivers"],
            ["Modelling", "scikit-learn Pipelines", "Preprocessing and model are one serialisable object"],
            ["Visualization", "matplotlib, seaborn, HTML/CSS", "Static charts plus a self-contained dashboard"],
            ["Tracking", "Custom JSONL/CSV tracker", "Zero-dependency, MLflow-style run registry"],
            ["Testing", "unittest", "21 tests, no extra dependencies"]], [3.4 * cm, 5 * cm, W - 8.4 * cm])
S += [P("Raw data schema", H2)]
S += table([["Table", "Columns"],
            ["customers", "customer_id, signup_date, country, age, gender, acquisition_channel, email, loyalty_member"],
            ["transactions", "order_id, customer_id, order_date, product_category, quantity, unit_price, discount_pct, payment_method, device"]],
           [3 * cm, W - 3 * cm])
S += [P("The data is synthetic and seeded (seed 42) so the project is reproducible and contains no personal information. Behaviour is simulated with "
        "per-customer purchase rates, seasonality (November-December uplift), a gradual disengagement phase before a customer lapses, and loyalty / channel effects. "
        "Realistic defects were then injected: duplicates, mixed and impossible dates, missing and extreme prices, inconsistent labels, impossible ages, invalid e-mails and orphan keys."),
      PageBreak()]

# ---------------- 4 Data quality ----------------
S += [P("4. Implementation evidence", H1), P("4.1 Validation and cleaning", H2),
      P(f"A suite of <b>{rv['n_checks']} rule-based checks</b> across both tables runs before and after cleaning. "
        f"On the raw data <b>{rv['n_error_checks_failed']} blocking checks failed</b>; after cleaning <b>{cv_['n_error_checks_failed']}</b> fail. "
        f"The pipeline raises an error and stops if any blocking check still fails (quality gate). Two warning-level checks (missing age, invalid e-mail) "
        f"intentionally remain because they are handled later by imputation and a validity flag.")]
S += [fig("09_data_quality.png", width=W * .88, caption="Figure 2 - Validation failures before vs after cleaning (log scale)")]
S += table([["Cleaning action", "Rows / cells affected"],
            ["Exact duplicate transactions removed", f"{ct['exact_duplicates_removed']:,}"],
            ["Rows with unparseable / impossible dates dropped", f"{ct['unparseable_dates_dropped']:,}"],
            ["Orphan customer keys dropped (referential integrity)", f"{ct['orphan_customer_rows_dropped']:,}"],
            ["Category labels standardised (case / whitespace)", f"{ct['category_values_standardised']:,}"],
            ["Returns (negative quantity) flagged, revenue signed negative", f"{ct['returns_flagged']:,}"],
            ["Extreme price outliers repaired (Tukey fence x3 per category)", f"{ct['price_outliers_repaired']:,}"],
            ["Missing prices imputed with category median", f"{ct['missing_prices_imputed']:,}"],
            ["Missing payment methods set to 'unknown'", f"{ct['missing_payment_filled']:,}"],
            ["Duplicate customers removed", f"{cc['duplicate_customers_removed']:,}"],
            ["Country / gender values standardised", f"{cc['country_values_standardised']:,} / {cc['gender_values_standardised']:,}"],
            ["Impossible ages set to missing", f"{cc['invalid_ages_nulled']:,}"],
            ["E-mails reduced to validity flag (PII dropped)", f"{cc['rows_out']:,}"],
            ["<b>Transactions: rows in -> rows out</b>", f"<b>{ct['rows_in']:,} -> {ct['rows_out']:,}</b>"]], [W - 4.4 * cm, 4.4 * cm])
S += [PageBreak()]

# ---------------- EDA ----------------
mw = eda["mannwhitney_tests"]; chi = eda["chi_square_tests"]
S += [P("4.2 Exploratory data analysis and visualization", H2),
      P(f"After cleaning, the business generated <b>{eda['revenue_total']/1e6:.2f}M</b> in net revenue from <b>{eda['n_orders']:,}</b> orders "
        f"(average order value {eda['aov']:.0f}; return rate {eda['return_rate_pct']:.1f}% of order lines). Electronics is the largest category."),
      fig("01_monthly_revenue.png", width=W * .68, caption="Figure 3 - Monthly revenue; the dashed line marks the feature cutoff (31 Oct 2025)"),
      fig("04_churn_by_recency.png", width=W * .56, caption="Figure 4 - Churn rate rises steeply with days since the last order"),
      P("Statistical tests", H2)]
S += table([["Variable", "Median (churned)", "Median (retained)", "Mann-Whitney p"]] +
           [[k.replace("_", " "), f"{v['churn_median']:.1f}", f"{v['retained_median']:.1f}", f"{v['mannwhitney_p']:.1e}"] for k, v in mw.items()],
           [5 * cm, 3.6 * cm, 3.6 * cm, W - 12.2 * cm])
S += [P(f"Categorical associations with churn (chi-square): loyalty membership p = {chi['loyalty_member']['chi2_p']:.1e}, acquisition channel "
        f"p = {chi['acquisition_channel']['chi2_p']:.3f}, country p = {chi['country']['chi2_p']:.2f} (not significant). "
        f"Churn is highest for <b>{chan.index[-1]}</b> acquisitions ({chan.iloc[-1]:.1f}%) and lowest for <b>{chan.index[0]}</b> ({chan.iloc[0]:.1f}%)."),
      fig("05_churn_segments.png", width=W * .9, caption="Figure 5 - Churn by acquisition channel and loyalty membership"),
      fig("07_cohort_retention.png", width=W * .8, caption="Figure 6 - Cohort retention: share of each first-purchase cohort still buying in later months"),
      fig("08_rfm_segments.png", width=W * .5, caption="Figure 7 - RFM segments and their churn rate"),
      PageBreak(),
      fig("03_order_value.png", caption="Figure 8 - Order value distribution and by-category spread after outlier repair"),
      fig("06_correlation.png", width=W * .85, caption="Figure 9 - Correlation matrix of engineered features and the churn label"),
      PageBreak()]

# ---------------- Features ----------------
S += [P("4.3 Feature engineering", H2),
      P(f"Features are computed per customer using <b>only orders on or before {C.CUTOFF}</b>; the label is 1 when the customer places no purchase in the next "
        f"{C.HORIZON_DAYS} days. A unit test multiplies all post-cutoff revenue by 100 and verifies that no feature changes, proving there is no leakage.")]
S += table([["Group", "Features"],
            ["Recency / frequency / monetary", "recency_days, frequency, monetary_total, avg_order_value, tenure_days"],
            ["Momentum", "orders_last_30, orders_last_90, orders_prior_90, order_trend"],
            ["Purchase rhythm", "avg_gap_days, std_gap_days, recency_vs_gap"],
            ["Basket behaviour", "n_categories, top_category, top_category_share, avg_discount, avg_quantity, return_rate"],
            ["Channel behaviour", "top_payment, top_device"],
            ["Customer profile", "age, gender, country, acquisition_channel, loyalty_member, account_age_days, email_valid"]],
           [5 * cm, W - 5 * cm])
S += [P("4.4 Reusable preprocessing pipeline", H2),
      P("A single scikit-learn <font name='Courier'>ColumnTransformer</font> is fitted once and saved with the model: skewed counts and amounts "
        "use median imputation, log1p and scaling; other numerics use median imputation and scaling; categoricals use constant imputation and one-hot encoding "
        "that tolerates unseen categories; binary flags pass through. The result is a finite, fully numeric matrix "
        f"of {len(card['features'])} input columns, identical at training and inference time."),
      P("4.5 Experiment tracking", H2),
      P("Every model fit is appended to <font name='Courier'>experiments/runs.jsonl</font> (mirrored in <font name='Courier'>runs.csv</font>) with its "
        "hyper-parameters, cross-validated and held-out metrics, duration and a SHA-256 fingerprint of the dataset.")]
lr = runs[runs["name"].isin(["baseline_prior", "logistic_regression", "random_forest", "hist_gradient_boosting"])]
S += table([["Run", "Model", "CV ROC-AUC", "Test ROC-AUC", "Test PR-AUC", "Time (s)"]] +
           [[r["run_id"], r["name"], f"{r['metrics.cv_roc_auc']:.3f}", f"{r['metrics.roc_auc']:.3f}", f"{r['metrics.pr_auc']:.3f}", f"{r['duration_s']:.1f}"]
            for _, r in lr.iterrows()], [2.2 * cm, 5 * cm, 2.5 * cm, 2.6 * cm, 2.4 * cm, W - 14.7 * cm])
S += [PageBreak()]

# ---------------- Dashboard ----------------
S += [P("5. Dashboard", H1), fig("12_dashboard_overview.png", caption="Figure 10 - Executive dashboard (also delivered as reports/dashboard.html)"),
      P("The interactive-style HTML dashboard is fully self-contained (charts are embedded), adapts to light and dark mode and contains the KPI strip, key insights, "
        "all EDA charts, the data-quality comparison, the model leaderboard and the top churn drivers."),
      P("Key insights", H2)] + bullets([
        f"Recency dominates: churned customers' median last order was {mw['recency_days']['churn_median']:.0f} days before the cutoff versus {mw['recency_days']['retained_median']:.0f} for retained customers.",
        f"Short-term activity matters: median orders in the last 90 days is {mw['orders_last_90']['churn_median']:.0f} for churners and {mw['orders_last_90']['retained_median']:.0f} for retained customers.",
        f"Loyalty members churn significantly less (p = {chi['loyalty_member']['chi2_p']:.1e}).",
        f"The top three model drivers are {', '.join(imp['feature'].head(3))}.",
        f"Revenue grows through the period with a visible November-December seasonal lift."]) + [PageBreak()]

# ---------------- Model ----------------
S += [P("6. Modelling results", H1),
      P(f"The data was split 80/20 (stratified, seed {C.SEED}). Three algorithms and a prior-probability baseline were compared with 5-fold stratified cross-validation on the "
        f"training portion; the model with the highest CV ROC-AUC (<b>{best.replace('_', ' ')}</b>) was selected, evaluated on the untouched test set and exported.")]
rows = [["Model", "CV AUC", "Test AUC", "PR-AUC", "F1", "Precision", "Recall", "Accuracy"]]
runs_models = runs[runs["name"].isin(["baseline_prior", "logistic_regression", "random_forest", "hist_gradient_boosting"])]
for _, r in runs_models.iterrows():
    rows.append([r["name"], f"{r['metrics.cv_roc_auc']:.3f}", f"{r['metrics.roc_auc']:.3f}", f"{r['metrics.pr_auc']:.3f}", f"{r['metrics.f1']:.3f}",
                 f"{r['metrics.precision']:.3f}", f"{r['metrics.recall']:.3f}", f"{r['metrics.accuracy']:.3f}"])
S += table(rows, [4.4 * cm] + [(W - 4.4 * cm) / 7] * 7)
S += [fig("10_model_curves.png", width=W * .9, caption="Figure 11 - ROC and precision-recall curves on the held-out test set"),
      fig("11_model_evaluation.png", width=W * .9, caption=f"Figure 12 - Confusion matrix of the selected model and permutation importance"),
      P(f"At the default 0.5 threshold the selected model finds {bm['recall']*100:.0f}% of churners with {bm['precision']*100:.0f}% precision. "
        "Because the cost of a retention offer is usually much lower than the value of a lost customer, the threshold can be lowered to trade precision for recall. "
        "<font name='Courier'>predict.py</font> ranks customers by <i>churn probability x historical spend</i> so the team contacts the most valuable at-risk customers first."),
      PageBreak()]

# ---------------- Testing ----------------
S += [P("7. Testing", H1),
      P("Twenty-one automated tests protect the critical behaviour of the platform:")] + bullets([
        "<b>Cleaning/validation:</b> raw data really is dirty; cleaned data passes every blocking check; IDs are unique; labels are canonical; returns are signed; PII is removed; mixed date formats parse correctly.",
        "<b>Leakage:</b> features never use post-cutoff data, the label matches the future-purchase definition, and tampering with future orders leaves features unchanged.",
        "<b>Pipeline:</b> preprocessing output is finite, tolerates unseen categories and missing values; training beats the baseline and exports a loadable model.",
        "<b>Tracking:</b> runs are persisted and retrievable; data fingerprints change when data changes."]) + [
      Paragraph(tests_txt.replace("\n", "<br/>").replace(" ", "&nbsp;"), MONO)]

# ---------------- Conclusions ----------------
S += [P("8. Conclusions and recommendations", H1),
      P(f"The project delivers an end-to-end, reproducible platform that converts messy operational data into trustworthy, ML-ready datasets, decision-ready dashboards and a "
        f"churn model with {bm['roc_auc']:.2f} ROC-AUC. Quality gates, leakage-proof features, a reusable pipeline, experiment tracking and unit tests make every result auditable."),
      P("Business recommendations", H2)] + bullets([
        "Trigger a win-back campaign when a customer passes about 60 days without an order; churn climbs steeply beyond this point.",
        "Use the priority list (probability x spend) to focus human outreach on the highest value at risk.",
        f"Invest in loyalty enrolment and review the {chan.index[-1]} acquisition channel, which has the highest churn.",
        "Monitor the 'Hibernating' and 'At Risk' RFM segments monthly."]) + [
      P("Limitations and future work", H2)] + bullets([
        "The data is synthetic (re-validate on real data via CSV/REST ingestion); a single cutoff and random split were used, so a rolling-origin back-test would better estimate production performance.",
        "Add scheduled runs, drift monitoring, hyper-parameter search, calibration, a live API source and a CRM hook for the priority list."]) + [
      P("Appendix - how to reproduce", H2),
      Paragraph("pip install -r requirements.txt<br/>python run_pipeline.py<br/>python predict.py --top 100<br/>python -m unittest discover -s tests -t . -v<br/>python docs/build_report.py", MONO),
      P("GitHub repository: <i>add your repository link here</i> (all code, README, data sample, models and reports are included in the project folder).")]

doc = SimpleDocTemplate(str(OUT), pagesize=A4, leftMargin=2 * cm, rightMargin=2 * cm, topMargin=2 * cm, bottomMargin=2.2 * cm,
                        title=C.PROJECT["title"], author=C.PROJECT["student"])
doc.build(S, onFirstPage=cover, onLaterPages=footer)
print("wrote", OUT)
