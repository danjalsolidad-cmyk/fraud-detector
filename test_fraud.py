"""Tests. Run with:  python -m unittest -v"""
import tempfile
import unittest
from pathlib import Path

import joblib
import pandas as pd

import features
import generate_data
import predict
import train


class DataTests(unittest.TestCase):
    def test_generator_shape_and_rate(self):
        df = generate_data.generate(n=5000, fraud_rate=0.02, seed=1)
        self.assertEqual(len(df), 5000)
        self.assertTrue(set(features.REQUIRED_RAW + ["is_fraud"]).issubset(df.columns))
        self.assertTrue(0.01 < df["is_fraud"].mean() < 0.035)

    def test_generator_is_reproducible(self):
        a = generate_data.generate(n=500, seed=3)
        b = generate_data.generate(n=500, seed=3)
        pd.testing.assert_frame_equal(a, b)


class FeatureTests(unittest.TestCase):
    def test_add_features(self):
        df = pd.DataFrame({
            "amount": [1000.0], "customer_avg_amount": [500.0], "hour": [3],
            "distance_from_home_km": [2.0], "txns_last_24h": [1], "new_device": [0],
            "foreign_transaction": [0], "merchant_category": ["fuel"],
        })
        out = features.add_features(df)
        self.assertEqual(out.loc[0, "amount_ratio"], 2.0)
        self.assertEqual(out.loc[0, "is_night"], 1)
        self.assertNotIn("amount_ratio", df.columns)  # input untouched

    def test_missing_column_error(self):
        with self.assertRaises(ValueError):
            features.add_features(pd.DataFrame({"amount": [1]}))


class EndToEndTests(unittest.TestCase):
    def test_train_and_predict(self):
        tmp = Path(tempfile.mkdtemp())
        data = tmp / "t.csv"
        generate_data.generate(n=6000, fraud_rate=0.03, seed=5).to_csv(data, index=False)
        summary = train.run(data, tmp / "art")

        self.assertIn(summary["selected_model"], summary["models"])
        for name in ("model.joblib", "metrics.json", "pr_curve.png", "confusion_matrix.png", "feature_importance.png"):
            self.assertTrue((tmp / "art" / name).exists(), name)
        # Should be far better than random guessing (PR-AUC of random ~ fraud rate).
        best = summary["models"][summary["selected_model"]]["test"]
        self.assertGreater(best["pr_auc"], 0.3)

        bundle = joblib.load(tmp / "art" / "model.joblib")
        scored = predict.score(pd.read_csv(data).head(200), bundle)
        self.assertTrue(scored["fraud_score"].between(0, 1).all())
        self.assertTrue(set(scored["flagged"].unique()).issubset({0, 1}))


if __name__ == "__main__":
    unittest.main()
