"""Data cleaning. Every step records how many rows/cells it touched so the report is auditable."""
from __future__ import annotations

import re

import numpy as np
import pandas as pd

from . import config as C

COUNTRY_MAP = {
    "india": "India", "in": "India", "usa": "USA", "us": "USA", "united states": "USA",
    "uk": "UK", "gb": "UK", "united kingdom": "UK", "germany": "Germany", "de": "Germany",
    "uae": "UAE", "ae": "UAE", "canada": "Canada", "ca": "Canada",
}
GENDER_MAP = {"f": "Female", "female": "Female", "m": "Male", "male": "Male", "o": "Other", "other": "Other"}
EMAIL_RE = re.compile(r"^[\w.+-]+@[\w-]+\.[\w.-]+$")
DATE_FORMATS = ("%Y-%m-%d", "%d-%b-%Y")


def parse_dates(s: pd.Series) -> pd.Series:
    """Parse a column that mixes several date formats; unparseable values become NaT."""
    s = s.astype("string").str.strip()
    out = pd.Series(pd.NaT, index=s.index, dtype="datetime64[ns]")
    for fmt in DATE_FORMATS:
        todo = out.isna() & s.notna()
        if not todo.any():
            break
        out[todo] = pd.to_datetime(s[todo], format=fmt, errors="coerce")
    return out


def clean_customers(raw: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    df, rep = raw.copy(), {}
    rep["rows_in"] = len(df)

    df["customer_id"] = df["customer_id"].astype("string").str.strip()
    before = len(df)
    df = df.drop_duplicates("customer_id", keep="first")
    rep["duplicate_customers_removed"] = before - len(df)

    c = df["country"].astype("string").str.strip().str.lower().map(COUNTRY_MAP)
    rep["country_values_standardised"] = int((c.notna() & (c != df["country"])).sum())
    df["country"] = c.fillna("Unknown")

    g = df["gender"].astype("string").str.strip().str.lower().map(GENDER_MAP)
    rep["gender_values_standardised"] = int((g.notna() & (g != df["gender"])).sum())
    df["gender"] = g.fillna("Unknown")

    age = pd.to_numeric(df["age"], errors="coerce")
    invalid = age.notna() & ~age.between(16, 90)
    rep["invalid_ages_nulled"] = int(invalid.sum())
    df["age"] = age.mask(invalid)
    rep["missing_age_remaining"] = int(df["age"].isna().sum())

    df["email_valid"] = df["email"].astype("string").apply(lambda e: bool(EMAIL_RE.match(e)) if pd.notna(e) else False).astype(int)
    rep["invalid_or_missing_emails_flagged"] = int((df["email_valid"] == 0).sum())
    df = df.drop(columns="email")                         # PII is not needed downstream

    df["signup_date"] = parse_dates(df["signup_date"])
    df["acquisition_channel"] = df["acquisition_channel"].astype("string").str.strip().str.lower()
    df["loyalty_member"] = pd.to_numeric(df["loyalty_member"], errors="coerce").fillna(0).astype(int)
    rep["rows_out"] = len(df)
    return df.reset_index(drop=True), rep


def clean_transactions(raw: pd.DataFrame, customers: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    df, rep = raw.copy(), {}
    rep["rows_in"] = len(df)

    # 1. exact duplicates
    before = len(df)
    df = df.drop_duplicates()
    rep["exact_duplicates_removed"] = before - len(df)

    # 2. dates
    df["order_date"] = parse_dates(df["order_date"])
    before = len(df)
    df = df[df["order_date"].notna()]
    rep["unparseable_dates_dropped"] = before - len(df)

    # 3. referential integrity
    before = len(df)
    df = df[df["customer_id"].isin(customers["customer_id"])]
    rep["orphan_customer_rows_dropped"] = before - len(df)

    # 4. text standardisation
    cat = df["product_category"].astype("string").str.strip().str.title()
    rep["category_values_standardised"] = int((cat != df["product_category"]).sum())
    df["product_category"] = cat
    df["payment_method"] = df["payment_method"].astype("string").str.strip().str.lower()
    rep["missing_payment_filled"] = int(df["payment_method"].isna().sum())
    df["payment_method"] = df["payment_method"].fillna("unknown")
    df["device"] = df["device"].astype("string").str.strip().str.lower().fillna("unknown")

    # 5. numeric typing, returns
    for col in ("quantity", "unit_price", "discount_pct"):
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df["is_return"] = (df["quantity"] < 0).astype(int)
    rep["returns_flagged"] = int(df["is_return"].sum())
    df["quantity"] = df["quantity"].abs().fillna(1)

    # 6. price outliers (Tukey fence x3 per category) -> NaN -> category median
    q1 = df.groupby("product_category")["unit_price"].transform(lambda s: s.quantile(.25))
    q3 = df.groupby("product_category")["unit_price"].transform(lambda s: s.quantile(.75))
    fence = q3 + 3 * (q3 - q1)
    out = df["unit_price"] > fence
    rep["price_outliers_repaired"] = int(out.sum())
    df.loc[out, "unit_price"] = np.nan
    med = df.groupby("product_category")["unit_price"].transform("median")
    rep["missing_prices_imputed"] = int(df["unit_price"].isna().sum())
    df["unit_price"] = df["unit_price"].fillna(med)
    df["discount_pct"] = df["discount_pct"].fillna(0).clip(0, 0.5)

    # 7. derived measures
    gross = df["quantity"] * df["unit_price"] * (1 - df["discount_pct"])
    df["net_revenue"] = np.where(df["is_return"] == 1, -gross, gross).round(2)

    df = df.sort_values(["order_date", "order_id"]).reset_index(drop=True)
    rep["rows_out"] = len(df)
    rep["rows_removed_total"] = rep["rows_in"] - rep["rows_out"]
    return df, rep
