"""Central configuration: paths, constants and schema definitions used across the pipeline."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RAW_DIR = ROOT / "data" / "raw"
PROCESSED_DIR = ROOT / "data" / "processed"
SAMPLE_DIR = ROOT / "data" / "sample"
MODELS_DIR = ROOT / "models"
REPORTS_DIR = ROOT / "reports"
FIG_DIR = REPORTS_DIR / "figures"
EXPERIMENTS_DIR = ROOT / "experiments"

SEED = 42
DATA_START = "2024-01-01"
DATA_END = "2025-12-31"
CUTOFF = "2025-10-31"      # features are computed using data up to (and including) this date
HORIZON_DAYS = 60          # label: did the customer buy again in the next 60 days?

CATEGORIES = ["Electronics", "Home", "Fashion", "Beauty", "Sports", "Grocery", "Books"]
COUNTRIES = ["India", "USA", "UK", "Germany", "UAE", "Canada"]
GENDERS = ["Female", "Male", "Other"]
CHANNELS = ["organic", "paid_search", "social", "referral", "email"]
PAYMENTS = ["card", "upi", "cod", "wallet", "netbanking", "unknown"]

# ---- ML feature schema -------------------------------------------------
SKEWED = ["monetary_total", "avg_order_value", "frequency", "recency_days", "tenure_days"]
NUMERIC = ["orders_last_30", "orders_last_90", "orders_prior_90", "order_trend",
           "avg_gap_days", "std_gap_days", "recency_vs_gap", "return_rate",
           "n_categories", "top_category_share", "avg_discount", "avg_quantity",
           "age", "account_age_days"]
CATEGORICAL = ["country", "gender", "acquisition_channel", "top_category",
               "top_payment", "top_device"]
BINARY = ["loyalty_member", "email_valid"]
FEATURE_COLS = SKEWED + NUMERIC + CATEGORICAL + BINARY
TARGET = "churned"

# ---- Project metadata (shown on the capstone report / dashboard) -------
PROJECT = {
    "title": "RetailIQ: AI-Ready Data Engineering & Visualization Platform",
    "subtitle": "Customer churn analytics for an online retailer",
    "student": "Yuvraj",
    "roll_no": "2601060092",
    "course": "Lab Capstone - AI-Ready Data Engineering",
}
