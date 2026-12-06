"""Rule-based data validation (a lightweight, dependency-free take on Great-Expectations-style checks)."""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path

import pandas as pd

from . import config as C
from .cleaning import COUNTRY_MAP, EMAIL_RE, parse_dates


@dataclass
class Check:
    table: str
    name: str
    failed: int
    total: int
    severity: str = "error"   # 'error' must be fixed by cleaning; 'warn' is handled later (imputation / flags)

    @property
    def passed(self) -> bool:
        return self.failed == 0

    @property
    def pass_rate(self) -> float:
        return 1.0 if self.total == 0 else 1 - self.failed / self.total

    def as_dict(self) -> dict:
        d = asdict(self)
        d.update(passed=self.passed, pass_rate=round(self.pass_rate, 5))
        return d


def validate_transactions(tx: pd.DataFrame, customers: pd.DataFrame) -> list[Check]:
    n, T = len(tx), "transactions"
    dates = parse_dates(tx["order_date"]) if tx["order_date"].dtype != "datetime64[ns]" else tx["order_date"]
    cat = tx["product_category"].astype("string").str.strip().str.title()
    price = pd.to_numeric(tx["unit_price"], errors="coerce")
    med = price.groupby(cat).transform("median")
    qty = pd.to_numeric(tx["quantity"], errors="coerce")
    disc = pd.to_numeric(tx["discount_pct"], errors="coerce")
    return [
        Check(T, "order_id_unique", int(tx["order_id"].duplicated().sum()), n),
        Check(T, "order_id_not_null", int(tx["order_id"].isna().sum()), n),
        Check(T, "customer_id_not_null", int(tx["customer_id"].isna().sum()), n),
        Check(T, "customer_fk_valid", int((~tx["customer_id"].isin(customers["customer_id"])).sum()), n),
        Check(T, "order_date_parseable", int(dates.isna().sum()), n),
        Check(T, "order_date_in_range", int(((dates < C.DATA_START) | (dates > C.DATA_END)).sum()), n),
        Check(T, "order_date_iso_format",
              int((~tx["order_date"].astype("string").str.match(r"^\d{4}-\d{2}-\d{2}$").fillna(False)).sum())
              if tx["order_date"].dtype != "datetime64[ns]" else 0, n),
        Check(T, "quantity_positive", int((qty <= 0).sum()), n),
        Check(T, "unit_price_not_null", int(price.isna().sum()), n),
        Check(T, "unit_price_positive", int((price <= 0).sum()), n),
        Check(T, "unit_price_no_extreme_outlier", int((price > 10 * med).sum()), n),
        Check(T, "discount_in_range_0_50pct", int(((disc < 0) | (disc > 0.5)).sum()), n),
        Check(T, "category_canonical", int((~tx["product_category"].isin(C.CATEGORIES)).sum()), n),
        Check(T, "payment_method_not_null", int(tx["payment_method"].isna().sum()), n),
    ]


def validate_customers(cu: pd.DataFrame) -> list[Check]:
    n, T = len(cu), "customers"
    age = pd.to_numeric(cu["age"], errors="coerce")
    if "email" in cu.columns:
        bad_email = int((~cu["email"].astype("string").apply(lambda e: bool(EMAIL_RE.match(e)) if pd.notna(e) else False)).sum())
    else:
        bad_email = int((cu["email_valid"] == 0).sum())
    return [
        Check(T, "customer_id_unique", int(cu["customer_id"].duplicated().sum()), n),
        Check(T, "country_canonical", int((~cu["country"].isin(C.COUNTRIES)).sum()), n),
        Check(T, "gender_canonical", int((~cu["gender"].isin(C.GENDERS)).sum()), n),
        Check(T, "age_plausible_16_90", int((age.notna() & ~age.between(16, 90)).sum()), n),
        Check(T, "age_complete", int(age.isna().sum()), n, "warn"),
        Check(T, "email_valid", bad_email, n, "warn"),
    ]


def summarize(checks: list[Check]) -> dict:
    return {
        "checks": [c.as_dict() for c in checks],
        "n_checks": len(checks),
        "n_passed": sum(c.passed for c in checks),
        "pass_rate": round(sum(c.passed for c in checks) / max(len(checks), 1), 4),
        "n_error_checks_failed": sum((not c.passed) and c.severity == "error" for c in checks),
        "n_warn_checks_failed": sum((not c.passed) and c.severity == "warn" for c in checks),
        "total_failed_cells": sum(c.failed for c in checks),
    }


def save_report(obj: dict, path: Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, default=str))
    return path
