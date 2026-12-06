"""Self-contained HTML dashboard (images embedded as base64, light/dark aware)."""
from __future__ import annotations

import base64
import html
from pathlib import Path

import pandas as pd

from . import config as C


def _img(path: Path, alt: str) -> str:
    b64 = base64.b64encode(Path(path).read_bytes()).decode()
    return f'<figure><img alt="{html.escape(alt)}" src="data:image/png;base64,{b64}"><figcaption>{html.escape(alt)}</figcaption></figure>'


def _table(df: pd.DataFrame) -> str:
    head = "".join(f"<th>{html.escape(str(c))}</th>" for c in df.columns)
    rows = "".join("<tr>" + "".join(f"<td>{html.escape(str(v))}</td>" for v in r) + "</tr>" for r in df.itertuples(index=False))
    return f"<div class='scroll'><table><thead><tr>{head}</tr></thead><tbody>{rows}</tbody></table></div>"


def build_dashboard(summary: dict, eda: dict, res: dict, figs: dict, clean_reports: dict, out: Path | None = None) -> Path:
    out = Path(out or C.REPORTS_DIR / "dashboard.html")
    P = C.PROJECT
    board = pd.DataFrame(res["results"]).T[["cv_roc_auc", "roc_auc", "pr_auc", "f1", "precision", "recall", "accuracy"]].round(3)
    board = board.sort_values("cv_roc_auc", ascending=False).reset_index(names="model")
    kpis = [("Revenue", f"{eda['revenue_total']/1e6:.2f}M"), ("Orders", f"{eda['n_orders']:,}"),
            ("Customers modelled", f"{eda['n_customers_modelled']:,}"), ("Avg order value", f"{eda['aov']:.0f}"),
            ("60-day churn", f"{eda['churn_rate_pct']:.1f}%"),
            ("Best model", f"{res['best'].replace('_', ' ')} - AUC {res['results'][res['best']]['roc_auc']:.3f}")]
    cards = "".join(f"<div class='kpi'><b>{v}</b><span>{k}</span></div>" for k, v in kpis)
    q = summary["validation"]
    imp = res["importance"].head(8).round(4)
    insights = [
        f"Recency is the strongest churn signal: median days since last order is {eda['mannwhitney_tests']['recency_days']['churn_median']:.0f} for churners vs {eda['mannwhitney_tests']['recency_days']['retained_median']:.0f} for retained customers.",
        f"Loyalty members churn less (chi-square p = {eda['chi_square_tests']['loyalty_member']['chi2_p']:.1e}); acquisition channel also matters (p = {eda['chi_square_tests']['acquisition_channel']['chi2_p']:.3f}).",
        f"Validation: {q['raw']['n_error_checks_failed']} blocking checks failed on raw data and {q['clean']['n_error_checks_failed']} after cleaning.",
        f"Selected model: {res['best']} (CV ROC-AUC {res['results'][res['best']]['cv_roc_auc']:.3f}, test ROC-AUC {res['results'][res['best']]['roc_auc']:.3f}).",
    ]
    li = "".join(f"<li>{html.escape(i)}</li>" for i in insights)
    doc = f"""<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>{html.escape(P['title'])}</title><style>
:root{{--bg:#f8fafc;--card:#fff;--ink:#0f172a;--mute:#64748b;--line:#e2e8f0;--acc:#0f766e;--acc2:#ea580c}}
@media(prefers-color-scheme:dark){{:root{{--bg:#0b1220;--card:#111a2e;--ink:#e2e8f0;--mute:#94a3b8;--line:#223049;--acc:#2dd4bf;--acc2:#fb923c}}}}
*{{box-sizing:border-box}}body{{margin:0;background:var(--bg);color:var(--ink);font:15px/1.55 system-ui,Segoe UI,Roboto,sans-serif}}
header{{padding:32px 5vw 8px}}h1{{margin:0;font-size:28px}}header p{{margin:4px 0 0;color:var(--mute)}}
main{{padding:12px 5vw 48px;max-width:1280px;margin:auto}}h2{{margin:36px 0 12px;font-size:19px;color:var(--acc)}}
.kpis{{display:grid;grid-template-columns:repeat(auto-fit,minmax(160px,1fr));gap:12px}}
.kpi{{background:var(--card);border:1px solid var(--line);border-radius:12px;padding:14px 16px}}
.kpi b{{display:block;font-size:22px;color:var(--acc)}}.kpi span{{color:var(--mute);font-size:12px}}
.grid{{display:grid;grid-template-columns:repeat(auto-fit,minmax(380px,1fr));gap:16px}}
figure{{margin:0;background:#fff;border:1px solid var(--line);border-radius:12px;padding:10px}}figure img{{width:100%;height:auto;display:block}}
figcaption{{color:#475569;font-size:12px;padding:4px 4px 0}}.scroll{{overflow-x:auto}}
table{{border-collapse:collapse;width:100%;background:var(--card);border:1px solid var(--line);border-radius:10px}}
th,td{{padding:8px 12px;border-bottom:1px solid var(--line);text-align:left;font-size:13px;white-space:nowrap}}th{{color:var(--mute)}}
ul{{padding-left:20px}}li{{margin:6px 0}}footer{{color:var(--mute);font-size:12px;padding:0 5vw 28px}}
</style></head><body>
<header><h1>{html.escape(P['title'])}</h1><p>{html.escape(P['subtitle'])} &middot; {html.escape(P['student'])} ({html.escape(P['roll_no'])})</p></header>
<main>
<div class="kpis">{cards}</div>
<h2>Key insights</h2><ul>{li}</ul>
<h2>Overview</h2>{_img(figs['dashboard'], 'Executive dashboard overview')}
<h2>Exploration</h2><div class="grid">
{_img(figs['monthly_revenue'], 'Monthly revenue and feature cutoff')}{_img(figs['churn_recency'], 'Churn by recency')}
{_img(figs['cohort'], 'Cohort retention')}{_img(figs['rfm'], 'RFM segments')}
{_img(figs['churn_segments'], 'Churn by channel and loyalty')}{_img(figs['order_value'], 'Order value distribution')}</div>
<h2>Data quality</h2>{_img(figs['data_quality'], 'Validation failures: raw vs cleaned')}
<h2>Models</h2>{_table(board)}<div class="grid" style="margin-top:16px">{_img(figs['model_curves'], 'ROC and PR curves')}{_img(figs['model_eval'], 'Confusion matrix and feature importance')}</div>
<h2>Top churn drivers</h2>{_table(imp)}
</main><footer>Generated by RetailIQ v1.0 &middot; cutoff {C.CUTOFF} &middot; horizon {C.HORIZON_DAYS} days</footer></body></html>"""
    out.write_text(doc, encoding="utf-8")
    return out
