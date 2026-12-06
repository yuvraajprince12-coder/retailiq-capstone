"""End-to-end orchestrator:  acquire -> validate -> clean -> re-validate -> EDA -> features -> train -> dashboard.

Usage
    python run_pipeline.py                       # generate synthetic data and run everything
    python run_pipeline.py --use-existing        # reuse data/raw/*.csv
    python run_pipeline.py --customers a.csv --transactions b.csv   # bring your own data
"""
from __future__ import annotations

import argparse
import json
import logging
import time

from . import config as C
from . import cleaning, dashboard, data_acquisition as acq, eda, features as feat, train, validation as val, viz
from .tracking import ExperimentTracker

log = logging.getLogger("retailiq")


def run(args: argparse.Namespace) -> dict:
    t0 = time.perf_counter()
    for d in (C.PROCESSED_DIR, C.MODELS_DIR, C.FIG_DIR, C.EXPERIMENTS_DIR):
        d.mkdir(parents=True, exist_ok=True)

    # 1. acquire ---------------------------------------------------------
    if not (args.use_existing or args.customers or args.transactions):
        acq.generate_raw_data(args.n_customers, args.seed)
    cust_raw, tx_raw = acq.load_raw(customers=args.customers, transactions=args.transactions)
    acq.write_sample(cust_raw, tx_raw)
    log.info("Loaded raw: %d customers, %d transactions", len(cust_raw), len(tx_raw))

    # 2. validate raw -----------------------------------------------------
    raw_val = val.summarize(val.validate_customers(cust_raw) + val.validate_transactions(tx_raw, cust_raw))

    # 3. clean ------------------------------------------------------------
    cust, rep_c = cleaning.clean_customers(cust_raw)
    tx, rep_t = cleaning.clean_transactions(tx_raw, cust)

    # 4. re-validate (quality gate) --------------------------------------
    clean_val = val.summarize(val.validate_customers(cust) + val.validate_transactions(tx, cust))
    if clean_val["n_error_checks_failed"]:
        raise SystemExit(f"Quality gate failed after cleaning: {clean_val}")
    cust.to_csv(C.PROCESSED_DIR / "customers_clean.csv", index=False)
    tx.to_csv(C.PROCESSED_DIR / "transactions_clean.csv", index=False)
    report = {"validation": {"raw": raw_val, "clean": clean_val},
              "cleaning": {"customers": rep_c, "transactions": rep_t}}
    val.save_report(report, C.REPORTS_DIR / "data_quality_report.json")

    # 5. features -----------------------------------------------------------
    f = feat.build_features(tx, cust)
    f.to_csv(C.PROCESSED_DIR / "features_ml_ready.csv", index=False)
    X_tr, X_te, y_tr, y_te = train.split(f, args.seed)
    X_tr.assign(**{C.TARGET: y_tr}).to_csv(C.PROCESSED_DIR / "train.csv", index=False)
    X_te.assign(**{C.TARGET: y_te}).to_csv(C.PROCESSED_DIR / "test.csv", index=False)

    # 6. EDA ----------------------------------------------------------------
    eda_summary, figs = eda.run_eda(tx, f)

    # 7. experiments ----------------------------------------------------------
    tracker = ExperimentTracker()
    res = train.run_experiments(f, tracker, args.seed)
    figs.update(data_quality=viz.fig_data_quality(raw_val, clean_val), model_curves=viz.fig_model_curves(res),
                model_eval=viz.fig_model_eval(res), architecture=viz.fig_architecture(),
                dashboard=viz.fig_dashboard(tx, f, res))
    res["importance"].to_csv(C.REPORTS_DIR / "feature_importance.csv", index=False)
    (C.REPORTS_DIR / "eda_summary.json").write_text(json.dumps(eda_summary, indent=2, default=float))

    # 8. dashboard ------------------------------------------------------------
    page = dashboard.build_dashboard({"validation": {"raw": raw_val, "clean": clean_val}}, eda_summary, res, figs, report)
    tracker.log_run("pipeline_run", params={"n_customers": args.n_customers, "seed": args.seed},
                    metrics={"raw_error_checks_failed": raw_val["n_error_checks_failed"],
                             "clean_error_checks_failed": clean_val["n_error_checks_failed"],
                             "rows_modelled": len(f), "best_cv_auc": res["results"][res["best"]]["cv_roc_auc"]},
                    tags={"stage": "pipeline"}, duration_s=time.perf_counter() - t0)
    log.info("Done in %.1fs. Best model: %s (test AUC %.3f). Dashboard: %s", time.perf_counter() - t0,
             res["best"], res["results"][res["best"]]["roc_auc"], page)
    return {"report": report, "eda": eda_summary, "res": res, "features": f, "figs": figs, "tx": tx, "dashboard": page}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--n-customers", type=int, default=3000)
    ap.add_argument("--seed", type=int, default=C.SEED)
    ap.add_argument("--use-existing", action="store_true", help="reuse files already in data/raw")
    ap.add_argument("--customers"); ap.add_argument("--transactions")
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s", datefmt="%H:%M:%S")
    return run(ap.parse_args(argv))


if __name__ == "__main__":
    main()
