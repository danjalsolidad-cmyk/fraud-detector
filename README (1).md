# Fraud Detector

A machine-learning pipeline that scores payment transactions for fraud risk.
Fraud is rare (about 1% of transactions), which makes it a good test of doing
ML properly: the right metrics, an honest train/validation/test split, and
decision-threshold tuning.

## Quick start

```bash
pip install -r requirements.txt

python generate_data.py          # creates transactions.csv (fake data)
python train.py                  # trains, evaluates, saves artifacts/
python generate_data.py --n 1000 --seed 99 --out new_transactions.csv
python predict.py new_transactions.csv
```

## Results on the demo data

20,000 synthetic transactions, 1.27% fraud. Numbers are from the held-out test set
(`artifacts/metrics.json` has the full details):

| Model | PR-AUC | ROC-AUC | Precision | Recall |
|-------|--------|---------|-----------|--------|
| Logistic regression (selected) | 0.84 | 0.99 | 0.87 | 0.76 |
| Gradient boosting | 0.81 | 0.98 | 0.78 | 0.71 |

Charts are saved in `artifacts/`: precision-recall curves, confusion matrix and
feature importance.

**Important:** the data is synthetic, generated with fraud patterns I chose (large
amounts relative to the customer's norm, night-time, new device, far from home,
bursts of activity). These scores show the pipeline works, not how it would
perform on real fraud. See "Using real data" below.

## What this project demonstrates

- **Imbalanced classification.** Accuracy is meaningless here (predicting "never
  fraud" is 98.7% accurate), so models are judged by PR-AUC, precision and recall.
- **No test-set leakage.** Data is split 60/20/20 into train, validation and test.
  The model is chosen and its threshold is tuned on validation only; the test set
  is used once for the final report.
- **Threshold tuning.** The alert threshold maximizes F1 on validation data rather
  than defaulting to 0.5. In production you would pick it from the cost of a missed
  fraud versus the cost of a false alarm.
- **Simple baseline first.** Gradient boosting started at 0.62 PR-AUC, worse than
  logistic regression, because deep trees memorized noise from ~150 fraud examples.
  Regularizing it (shallow trees, minimum leaf size) lifted it to 0.81. The simple
  model still won, which is normal when signals are mostly additive.
- **Feature engineering.** `amount_ratio` (amount vs the customer's usual spend) and
  `is_night` are derived in `features.py`, shared by training and prediction so the
  two can never disagree.
- **Explainability.** Permutation importance shows which features drive the score.

## Files

| File | Purpose |
|------|---------|
| `generate_data.py` | Creates fictional transactions with realistic fraud patterns |
| `features.py` | Feature engineering shared by training and prediction |
| `train.py` | Trains and compares models, tunes threshold, saves model and charts |
| `predict.py` | Scores a new CSV and flags high-risk transactions |
| `test_fraud.py` | Tests, run with `python -m unittest -v` |

## Using real data

Download the public [Credit Card Fraud Detection dataset](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud)
from Kaggle (about 0.17% fraud, anonymized features V1-V28). To use it, change the
column lists in `features.py` (`NUMERIC`, `CATEGORICAL`, `REQUIRED_RAW`), set the
target to `Class`, and keep the rest of the pipeline. Expect lower precision and a
bigger gain from gradient boosting on real data.

## Ideas for extending it

- SHAP values for per-transaction explanations (`pip install shap`)
- Serve the model with FastAPI: `POST /score` returns a fraud score
- A Streamlit page where you enter a transaction and see its risk
- Cost-based threshold: choose the cut-off that minimizes expected loss
- Monitor drift: compare score distributions over time
