"""Score new transactions with the trained model.

Usage:
    python predict.py new_transactions.csv
    python predict.py new_transactions.csv --model artifacts/model.joblib --out scored.csv

The input needs the same raw columns as the training data (amount,
customer_avg_amount, hour, distance_from_home_km, txns_last_24h, new_device,
foreign_transaction, merchant_category). An is_fraud column is optional; if
present, a quick accuracy check is printed.
"""
import argparse

import joblib
import pandas as pd

from features import add_features


def score(df: pd.DataFrame, bundle: dict) -> pd.DataFrame:
    """Return a copy of df with fraud_score (0-1) and flagged (0/1) columns."""
    featured = add_features(df)
    scores = bundle["pipeline"].predict_proba(featured[bundle["features"]])[:, 1]
    out = df.copy()
    out["fraud_score"] = scores.round(4)
    out["flagged"] = (scores >= bundle["threshold"]).astype(int)
    return out


def main():
    parser = argparse.ArgumentParser(description="Score transactions for fraud risk.")
    parser.add_argument("data", help="CSV of transactions to score")
    parser.add_argument("--model", default="artifacts/model.joblib")
    parser.add_argument("--out", default="scored_transactions.csv")
    parser.add_argument("--show", type=int, default=10, help="How many top-risk rows to print")
    args = parser.parse_args()

    bundle = joblib.load(args.model)
    scored = score(pd.read_csv(args.data), bundle)
    scored.to_csv(args.out, index=False)

    flagged = scored["flagged"].sum()
    print(f"Scored {len(scored):,} transactions; flagged {flagged:,} "
          f"({100 * flagged / len(scored):.2f}%) at threshold {bundle['threshold']:.3f}")
    if "is_fraud" in scored.columns:
        caught = int(((scored["flagged"] == 1) & (scored["is_fraud"] == 1)).sum())
        total_fraud = int(scored["is_fraud"].sum())
        print(f"Of {total_fraud} real fraud cases, {caught} were flagged.")

    cols = [c for c in ["transaction_id", "amount", "merchant_category", "hour", "fraud_score", "flagged"] if c in scored.columns]
    print(f"\nTop {args.show} highest-risk transactions:")
    print(scored.sort_values("fraud_score", ascending=False).head(args.show)[cols].to_string(index=False))
    print(f"\nSaved to {args.out}")


if __name__ == "__main__":
    main()
