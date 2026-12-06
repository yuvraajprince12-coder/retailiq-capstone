"""Data acquisition layer.

Three interchangeable sources feed the same raw schema:
  1. ``generate_raw_data``  - reproducible synthetic retail data with realistic quality problems
  2. ``fetch_api``          - generic JSON REST API ingestion with retries
  3. ``load_raw``           - load user supplied CSV files

Raw tables
  customers     customer_id, signup_date, country, age, gender, acquisition_channel, email, loyalty_member
  transactions  order_id, customer_id, order_date, product_category, quantity, unit_price,
                discount_pct, payment_method, device
"""
from __future__ import annotations

import logging
import time
from pathlib import Path

import numpy as np
import pandas as pd

from . import config as C

log = logging.getLogger(__name__)

_BASE_PRICE = {"Electronics": 120, "Home": 45, "Fashion": 35, "Beauty": 20,
               "Sports": 50, "Grocery": 12, "Books": 15}
_ISO = {"India": "IN", "USA": "US", "UK": "GB", "Germany": "DE", "UAE": "AE", "Canada": "CA"}


# --------------------------------------------------------------------------
# 1. Synthetic generator
# --------------------------------------------------------------------------
def _simulate_clean(n_customers: int, rng: np.random.Generator):
    days = pd.date_range(C.DATA_START, C.DATA_END)
    nd = len(days)
    ids = np.array([f"C{i:05d}" for i in range(1, n_customers + 1)])

    signup = pd.Timestamp("2023-01-01") + pd.to_timedelta(rng.integers(0, 1035, n_customers), unit="D")
    channel = rng.choice(C.CHANNELS, n_customers, p=[0.30, 0.25, 0.20, 0.15, 0.10])
    loyalty = (rng.random(n_customers) < 0.35).astype(int)
    country = rng.choice(C.COUNTRIES, n_customers, p=[0.45, 0.20, 0.12, 0.08, 0.08, 0.07])
    gender = rng.choice(C.GENDERS, n_customers, p=[0.48, 0.48, 0.04])
    age = np.clip(rng.normal(35, 11, n_customers), 18, 75).round().astype(int)

    # latent behaviour: purchase rate (orders / month) and lapse date
    rate = (rng.gamma(1.5, 0.9, n_customers) + 0.15) * np.where(loyalty == 1, 1.3, 1.0)
    p_lapse = 0.35 + 0.12 * (channel == "social") - 0.10 * (channel == "referral") - 0.12 * loyalty
    lapses = rng.random(n_customers) < np.clip(p_lapse, 0.05, 0.9)
    signup_num = (signup - pd.Timestamp(C.DATA_START)).days.values
    lapse_num = np.where(lapses, np.maximum(signup_num, 0) + 30 + rng.integers(0, 700, n_customers), 10_000)

    day_num = np.arange(nd)
    season = 1 + 0.30 * np.isin(days.month, [11, 12]) + 0.10 * (days.month == 7)
    started = day_num[None, :] >= signup_num[:, None]
    active = day_num[None, :] < lapse_num[:, None]
    fade = np.clip((lapse_num[:, None] - day_num[None, :]) / 60, 0.3, 1.0)   # gradual disengagement
    lam = (rate[:, None] / 30) * season[None, :] * started * np.where(active, fade, 0.04)
    counts = rng.poisson(lam)

    ci, di = np.nonzero(counts)
    reps = counts[ci, di]
    ci, di = np.repeat(ci, reps), np.repeat(di, reps)
    n = len(ci)
    order = np.argsort(di, kind="stable")
    ci, di = ci[order], di[order]

    fav = rng.integers(0, len(C.CATEGORIES), n_customers)
    pick_fav = rng.random(n) < 0.5
    cat_idx = np.where(pick_fav, fav[ci], rng.integers(0, len(C.CATEGORIES), n))
    category = np.array(C.CATEGORIES)[cat_idx]
    price = np.array([_BASE_PRICE[c] for c in category]) * rng.lognormal(0, 0.35, n)
    qty = np.clip(1 + rng.poisson(0.4, n) + (category == "Grocery") * rng.poisson(1.5, n), 1, 8)
    discount = rng.choice([0, 0, 0, 0.05, 0.10, 0.15, 0.20, 0.30], n)
    tx = pd.DataFrame({
        "order_id": [f"O{i:07d}" for i in range(1, n + 1)],
        "customer_id": ids[ci],
        "order_date": days[di],
        "product_category": category,
        "quantity": qty,
        "unit_price": price.round(2),
        "discount_pct": discount,
        "payment_method": rng.choice(["card", "upi", "cod", "wallet", "netbanking"], n, p=[.35, .30, .15, .12, .08]),
        "device": rng.choice(["mobile", "desktop", "tablet"], n, p=[.58, .34, .08]),
    })
    cust = pd.DataFrame({
        "customer_id": ids, "signup_date": signup, "country": country, "age": age.astype(float),
        "gender": gender, "acquisition_channel": channel,
        "email": [f"user{i}@example.com" for i in range(1, n_customers + 1)],
        "loyalty_member": loyalty,
    })
    return cust, tx


def _inject_issues(cust: pd.DataFrame, tx: pd.DataFrame, rng: np.random.Generator):
    """Corrupt the clean tables the way real-world exports are corrupted."""
    cust, tx = cust.copy(), tx.copy()
    n, m = len(tx), len(cust)

    # --- transactions ---
    tx["order_date"] = tx["order_date"].dt.strftime("%Y-%m-%d")
    alt = rng.random(n) < 0.08                                   # mixed date format
    tx.loc[alt, "order_date"] = pd.to_datetime(tx.loc[alt, "order_date"]).dt.strftime("%d-%b-%Y")
    bad = rng.random(n) < 0.008                                   # impossible dates
    tx.loc[bad, "order_date"] = rng.choice(["N/A", "2025-02-30", "0000-00-00", ""], bad.sum())
    tx["unit_price"] = tx["unit_price"].astype(float)
    tx.loc[rng.random(n) < 0.03, "unit_price"] = np.nan           # missing price
    out = rng.random(n) < 0.004                                   # extreme outliers
    tx.loc[out, "unit_price"] = tx.loc[out, "unit_price"] * 50
    tx.loc[rng.random(n) < 0.02, "payment_method"] = np.nan
    r = rng.random(n)
    cat = tx["product_category"].copy()
    cat[r < 0.08] = cat[r < 0.08].str.upper()
    cat[(r >= 0.08) & (r < 0.14)] = cat[(r >= 0.08) & (r < 0.14)] + " "
    cat[(r >= 0.14) & (r < 0.17)] = cat[(r >= 0.14) & (r < 0.17)].str.lower()
    tx["product_category"] = cat
    ret = rng.random(n) < 0.012                                   # returns recorded as negative qty
    tx.loc[ret, "quantity"] = -tx.loc[ret, "quantity"]
    tx.loc[rng.random(n) < 0.003, "customer_id"] = "C99999"      # orphan keys
    dup = tx.sample(frac=0.02, random_state=int(rng.integers(0, 10_000)))
    tx = pd.concat([tx, dup]).sample(frac=1, random_state=int(rng.integers(0, 10_000))).reset_index(drop=True)

    # --- customers ---
    variant = rng.random(m)
    c = cust["country"].copy()
    c[variant < 0.08] = c[variant < 0.08].str.lower()
    c[(variant >= 0.08) & (variant < 0.14)] = c[(variant >= 0.08) & (variant < 0.14)].str.upper()
    c[(variant >= 0.14) & (variant < 0.20)] = c[(variant >= 0.14) & (variant < 0.20)] + " "
    iso_mask = (variant >= 0.20) & (variant < 0.26)
    c[iso_mask] = c[iso_mask].map(_ISO)
    cust["country"] = c
    g = cust["gender"].copy()
    gv = rng.random(m)
    g[gv < 0.10] = g[gv < 0.10].str[0]                            # F / M / O
    g[(gv >= 0.10) & (gv < 0.18)] = g[(gv >= 0.10) & (gv < 0.18)].str.lower()
    cust["gender"] = g
    cust.loc[rng.random(m) < 0.05, "age"] = np.nan
    wrong = rng.random(m) < 0.006
    cust.loc[wrong, "age"] = rng.choice([999, -1, 0], wrong.sum())
    em = rng.random(m)
    cust.loc[em < 0.03, "email"] = cust.loc[em < 0.03, "email"].str.replace("@", "", regex=False)
    cust.loc[(em >= 0.03) & (em < 0.05), "email"] = np.nan
    cust["signup_date"] = cust["signup_date"].dt.strftime("%Y-%m-%d")
    cust = pd.concat([cust, cust.sample(frac=0.01, random_state=1)]).reset_index(drop=True)
    return cust, tx


def generate_raw_data(n_customers: int = 3000, seed: int = C.SEED, out_dir: Path = C.RAW_DIR) -> dict:
    """Create reproducible raw CSVs. Returns {'customers': path, 'transactions': path}."""
    rng = np.random.default_rng(seed)
    cust, tx = _simulate_clean(n_customers, rng)
    cust_raw, tx_raw = _inject_issues(cust, tx, rng)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = {"customers": out_dir / "customers.csv", "transactions": out_dir / "transactions.csv"}
    cust_raw.to_csv(paths["customers"], index=False)
    tx_raw.to_csv(paths["transactions"], index=False)
    log.info("Generated %d customers and %d transactions -> %s", len(cust_raw), len(tx_raw), out_dir)
    return paths


# --------------------------------------------------------------------------
# 2. REST API ingestion
# --------------------------------------------------------------------------
def fetch_api(url: str, params: dict | None = None, records_key: str | None = None,
              retries: int = 3, backoff: float = 1.5, timeout: int = 15) -> pd.DataFrame:
    """Download JSON from a REST endpoint and return a DataFrame (exponential-backoff retries)."""
    import requests
    last = None
    for attempt in range(1, retries + 1):
        try:
            resp = requests.get(url, params=params, timeout=timeout)
            resp.raise_for_status()
            payload = resp.json()
            if records_key:
                payload = payload[records_key]
            return pd.json_normalize(payload)
        except Exception as exc:                          # noqa: BLE001
            last = exc
            log.warning("API attempt %d/%d failed: %s", attempt, retries, exc)
            time.sleep(backoff ** attempt)
    raise RuntimeError(f"Could not fetch {url}: {last}")


# --------------------------------------------------------------------------
# 3. Loading raw files
# --------------------------------------------------------------------------
def load_raw(raw_dir: Path = C.RAW_DIR, customers: Path | None = None,
             transactions: Path | None = None) -> tuple[pd.DataFrame, pd.DataFrame]:
    customers = Path(customers or Path(raw_dir) / "customers.csv")
    transactions = Path(transactions or Path(raw_dir) / "transactions.csv")
    return pd.read_csv(customers), pd.read_csv(transactions)


def write_sample(cust: pd.DataFrame, tx: pd.DataFrame, n_customers: int = 150, out_dir: Path = C.SAMPLE_DIR):
    """Small committed sample so the repo works without generating data."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    keep = cust["customer_id"].drop_duplicates().head(n_customers)
    cust[cust["customer_id"].isin(keep)].to_csv(out_dir / "customers_sample.csv", index=False)
    tx[tx["customer_id"].isin(keep)].to_csv(out_dir / "transactions_sample.csv", index=False)
