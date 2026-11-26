"""Shared feature engineering, used by both training and prediction."""
import pandas as pd

NUMERIC = [
    "amount",
    "customer_avg_amount",
    "amount_ratio",
    "hour",
    "is_night",
    "distance_from_home_km",
    "txns_last_24h",
    "new_device",
    "foreign_transaction",
]
CATEGORICAL = ["merchant_category"]
FEATURES = NUMERIC + CATEGORICAL
TARGET = "is_fraud"

REQUIRED_RAW = [
    "amount",
    "customer_avg_amount",
    "hour",
    "distance_from_home_km",
    "txns_last_24h",
    "new_device",
    "foreign_transaction",
    "merchant_category",
]


def add_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add derived columns. Returns a copy; the input is not modified."""
    missing = [c for c in REQUIRED_RAW if c not in df.columns]
    if missing:
        raise ValueError(f"Missing required column(s): {', '.join(missing)}")
    out = df.copy()
    # How unusual is this amount for this customer? Often the strongest signal.
    out["amount_ratio"] = out["amount"] / out["customer_avg_amount"].clip(lower=1)
    out["is_night"] = out["hour"].between(0, 5).astype(int)
    return out
