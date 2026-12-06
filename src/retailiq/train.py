"""Model training, cross-validated model selection, experiment tracking and model export."""
from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, average_precision_score, f1_score, precision_score,
                             recall_score, roc_auc_score)
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline

from . import config as C
from .preprocessing import build_preprocessor
from .tracking import ExperimentTracker, dataframe_fingerprint


def candidate_models(seed: int = C.SEED) -> dict:
    return {
        "baseline_prior": DummyClassifier(strategy="prior"),
        "logistic_regression": LogisticRegression(max_iter=2000, C=1.0, class_weight="balanced"),
        "random_forest": RandomForestClassifier(n_estimators=300, max_depth=8, min_samples_leaf=10,
                                                class_weight="balanced_subsample", n_jobs=-1, random_state=seed),
        "hist_gradient_boosting": HistGradientBoostingClassifier(learning_rate=0.05, max_depth=4, max_iter=250,
                                                                 l2_regularization=1.0, random_state=seed),
    }


def split(features: pd.DataFrame, seed: int = C.SEED, test_size: float = 0.2):
    X, y = features[C.FEATURE_COLS], features[C.TARGET].astype(int)
    return train_test_split(X, y, test_size=test_size, stratify=y, random_state=seed)


def evaluate(y_true, proba, threshold: float = 0.5) -> dict:
    pred = (proba >= threshold).astype(int)
    return {
        "roc_auc": roc_auc_score(y_true, proba), "pr_auc": average_precision_score(y_true, proba),
        "accuracy": accuracy_score(y_true, pred), "precision": precision_score(y_true, pred, zero_division=0),
        "recall": recall_score(y_true, pred, zero_division=0), "f1": f1_score(y_true, pred, zero_division=0),
    }


def run_experiments(features: pd.DataFrame, tracker: ExperimentTracker, seed: int = C.SEED,
                    models_dir: Path = C.MODELS_DIR) -> dict:
    models_dir = Path(models_dir)
    models_dir.mkdir(parents=True, exist_ok=True)
    X_tr, X_te, y_tr, y_te = split(features, seed)
    fingerprint = dataframe_fingerprint(features[C.FEATURE_COLS + [C.TARGET]])
    cv = StratifiedKFold(5, shuffle=True, random_state=seed)

    results, fitted = {}, {}
    for name, est in candidate_models(seed).items():
        pipe = Pipeline([("prep", build_preprocessor()), ("model", est)])
        with tracker.timer() as t:
            cv_auc = cross_val_score(pipe, X_tr, y_tr, cv=cv, scoring="roc_auc", n_jobs=1)
            pipe.fit(X_tr, y_tr)
            proba = pipe.predict_proba(X_te)[:, 1]
        m = evaluate(y_te, proba)
        m.update(cv_roc_auc=cv_auc.mean(), cv_roc_auc_std=cv_auc.std())
        tracker.log_run(name, params={k: v for k, v in est.get_params().items() if isinstance(v, (int, float, str, bool, type(None)))},
                        metrics=m, tags={"data_fingerprint": fingerprint, "cutoff": C.CUTOFF,
                                         "n_train": len(X_tr), "n_test": len(X_te)}, duration_s=t.elapsed)
        results[name], fitted[name] = m, (pipe, proba)

    best = max((k for k in results if k != "baseline_prior"), key=lambda k: results[k]["cv_roc_auc"])
    pipe, proba = fitted[best]

    imp = permutation_importance(pipe, X_te, y_te, scoring="roc_auc", n_repeats=8, random_state=seed, n_jobs=1)
    importance = (pd.DataFrame({"feature": X_te.columns, "importance": imp.importances_mean, "std": imp.importances_std})
                  .sort_values("importance", ascending=False).reset_index(drop=True))

    joblib.dump(pipe, models_dir / "best_model.joblib")
    joblib.dump(pipe.named_steps["prep"], models_dir / "preprocessor.joblib")
    card = {"model": best, "metrics_test": results[best], "features": C.FEATURE_COLS, "target": C.TARGET,
            "cutoff": C.CUTOFF, "horizon_days": C.HORIZON_DAYS, "data_fingerprint": fingerprint,
            "n_train": len(X_tr), "n_test": len(X_te), "churn_rate": float(features[C.TARGET].mean()),
            "top_features": importance.head(8)["feature"].tolist()}
    (models_dir / "model_card.json").write_text(json.dumps(card, indent=2, default=float))
    tracker.log_run("final_export", params={"selected_model": best}, metrics=results[best],
                    artifacts={"model": models_dir / "best_model.joblib", "preprocessor": models_dir / "preprocessor.joblib"},
                    tags={"stage": "export", "data_fingerprint": fingerprint})

    return {"results": results, "best": best, "importance": importance, "y_test": y_te.values,
            "proba": {k: v[1] for k, v in fitted.items()}, "pipeline": pipe, "X_test": X_te, "card": card}
