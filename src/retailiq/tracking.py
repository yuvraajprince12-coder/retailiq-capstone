"""Minimal experiment tracker (MLflow-style) that appends runs to experiments/runs.jsonl and runs.csv."""
from __future__ import annotations

import hashlib
import json
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from . import config as C


def dataframe_fingerprint(df: pd.DataFrame) -> str:
    """Stable short hash of a DataFrame so every run records exactly which data it saw."""
    h = pd.util.hash_pandas_object(df, index=False).values.tobytes()
    return hashlib.sha256(h).hexdigest()[:12]


class ExperimentTracker:
    def __init__(self, experiment: str = "churn", directory: Path = C.EXPERIMENTS_DIR):
        self.experiment = experiment
        self.dir = Path(directory)
        self.dir.mkdir(parents=True, exist_ok=True)
        self.jsonl = self.dir / "runs.jsonl"
        self.csv = self.dir / "runs.csv"

    def log_run(self, name: str, params: dict, metrics: dict, artifacts: dict | None = None,
                tags: dict | None = None, duration_s: float | None = None) -> dict:
        run = {
            "run_id": uuid.uuid4().hex[:8], "experiment": self.experiment, "name": name,
            "timestamp": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "duration_s": None if duration_s is None else round(duration_s, 2),
            "params": params, "metrics": {k: round(float(v), 5) for k, v in metrics.items()},
            "artifacts": {k: str(v) for k, v in (artifacts or {}).items()}, "tags": tags or {},
        }
        with open(self.jsonl, "a") as fh:
            fh.write(json.dumps(run, default=str) + "\n")
        self._rewrite_csv()
        return run

    def runs(self) -> pd.DataFrame:
        if not self.jsonl.exists():
            return pd.DataFrame()
        rows = [json.loads(line) for line in self.jsonl.read_text().splitlines() if line.strip()]
        return pd.json_normalize(rows)

    def _rewrite_csv(self) -> None:
        self.runs().to_csv(self.csv, index=False)

    def best(self, metric: str = "metrics.cv_roc_auc") -> pd.Series:
        df = self.runs()
        return df.sort_values(metric, ascending=False).iloc[0]

    def timer(self):
        return _Timer()


class _Timer:
    def __enter__(self):
        self.t0 = time.perf_counter()
        return self

    def __exit__(self, *exc):
        self.elapsed = time.perf_counter() - self.t0
