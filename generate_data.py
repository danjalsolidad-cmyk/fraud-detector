"""Generate synthetic payment transactions with a small share of fraud.

Everything here is fictional. Fraud is made to look different from normal
activity in realistic but imperfect ways (bigger amounts than the customer's
norm, night-time, new device, far from home, bursts of activity, riskier
merchant types), so the model has something to learn but can't be perfect.

Usage:
    python generate_data.py                       # writes transactions.csv
    python generate_data.py --n 50000 --fraud-rate 0.01 --seed 7 --out big.csv
"""
import argparse

import numpy as np
import pandas as pd

CATEGORIES = ["groceries", "fuel", "restaurants", "electronics", "travel", "online_services", "utilities"]
LEGIT_WEIGHTS = [0.28, 0.16, 0.18, 0.06, 0.05, 0.12, 0.15]
FRAUD_WEIGHTS = [0.04, 0.04, 0.05, 0.32, 0.20, 0.31, 0.04]


def generate(n: int = 20000, fraud_rate: float = 0.012, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    fraud = rng.random(n) < fraud_rate
    legit = ~fraud
    n_f, n_l = fraud.sum(), legit.sum()

    # What the customer normally spends (KES).
    customer_avg = rng.lognormal(mean=6.2, sigma=0.5, size=n)

    amount = np.empty(n)
    amount[legit] = customer_avg[legit] * rng.lognormal(0.0, 0.55, n_l)
    amount[fraud] = customer_avg[fraud] * rng.lognormal(1.3, 0.9, n_f)

    # Hour of day: normal people shop in the daytime and evening.
    day_hours = np.arange(24)
    day_probs = np.array([1, 1, 1, 1, 1, 2, 4, 7, 9, 9, 8, 8, 9, 8, 7, 7, 8, 9, 9, 8, 6, 4, 2, 1], dtype=float)
    day_probs /= day_probs.sum()
    hour = rng.choice(day_hours, size=n, p=day_probs)
    night_fraud = fraud & (rng.random(n) < 0.45)
    hour[night_fraud] = rng.integers(0, 6, night_fraud.sum())

    # Distance from the customer's home area.
    distance = rng.exponential(scale=6.0, size=n)
    far_fraud = fraud & (rng.random(n) < 0.40)
    distance[far_fraud] = rng.uniform(60, 450, far_fraud.sum())

    # Activity burst in the last 24 hours.
    txns_24h = np.where(fraud, rng.poisson(5.0, n), rng.poisson(2.0, n))

    new_device = np.where(fraud, rng.random(n) < 0.45, rng.random(n) < 0.03).astype(int)
    foreign = np.where(fraud, rng.random(n) < 0.25, rng.random(n) < 0.02).astype(int)

    category = np.empty(n, dtype=object)
    category[legit] = rng.choice(CATEGORIES, size=n_l, p=LEGIT_WEIGHTS)
    category[fraud] = rng.choice(CATEGORIES, size=n_f, p=FRAUD_WEIGHTS)

    df = pd.DataFrame({
        "transaction_id": [f"T{i:07d}" for i in range(n)],
        "amount": amount.round(2),
        "customer_avg_amount": customer_avg.round(2),
        "hour": hour,
        "distance_from_home_km": distance.round(1),
        "txns_last_24h": txns_24h,
        "new_device": new_device,
        "foreign_transaction": foreign,
        "merchant_category": category,
        "is_fraud": fraud.astype(int),
    })
    return df


def main():
    parser = argparse.ArgumentParser(description="Generate synthetic fraud data.")
    parser.add_argument("--n", type=int, default=20000, help="Number of transactions")
    parser.add_argument("--fraud-rate", type=float, default=0.012)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out", default="transactions.csv")
    args = parser.parse_args()

    df = generate(args.n, args.fraud_rate, args.seed)
    df.to_csv(args.out, index=False)
    print(f"Wrote {len(df):,} transactions ({df['is_fraud'].sum():,} fraud, "
          f"{100 * df['is_fraud'].mean():.2f}%) to {args.out}")


if __name__ == "__main__":
    main()
