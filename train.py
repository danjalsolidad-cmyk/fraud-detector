"""Train and evaluate fraud detection models.

Compares a simple baseline (logistic regression) with gradient boosting,
picks the better one using a validation split (never the test set), tunes the
decision threshold on that same validation split, and then reports honest
results on the untouched test set.

Usage:
    python train.py                              # uses transactions.csv
    python train.py --data transactions.csv --out artifacts
"""
import argparse
import json
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from features import CATEGORICAL, FEATURES, NUMERIC, TARGET, add_features

SEED = 42


def make_pipeline(model, scale: bool) -> Pipeline:
    numeric = StandardScaler() if scale else "passthrough"
    pre = ColumnTransformer([
        ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), CATEGORICAL),
        ("num", numeric, NUMERIC),
    ])
    return Pipeline([("pre", pre), ("model", model)])


def candidate_models() -> dict:
    return {
        "Logistic regression": make_pipeline(
            LogisticRegression(max_iter=1000, class_weight="balanced"), scale=True
        ),
        "Gradient boosting": make_pipeline(
            # Shallow trees and strong regularization: with only ~150 fraud
            # examples, deeper boosted trees memorize noise (validation PR-AUC
            # was 0.70 with defaults vs ~0.90 here). Class weights are skipped
            # because the decision threshold is tuned separately anyway.
            HistGradientBoostingClassifier(
                max_iter=150, learning_rate=0.05, max_depth=3,
                min_samples_leaf=40, l2_regularization=1.0, random_state=SEED,
            ),
            scale=False,
        ),
    }


def best_f1_threshold(y_true, scores) -> float:
    """Threshold that maximizes F1 on the given (validation) data."""
    precision, recall, thresholds = precision_recall_curve(y_true, scores)
    f1 = 2 * precision[:-1] * recall[:-1] / np.clip(precision[:-1] + recall[:-1], 1e-12, None)
    return float(thresholds[int(np.argmax(f1))])


def evaluate(y_true, scores, threshold) -> dict:
    pred = (scores >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, pred, labels=[0, 1]).ravel()
    return {
        "threshold": round(float(threshold), 4),
        "pr_auc": round(float(average_precision_score(y_true, scores)), 4),
        "roc_auc": round(float(roc_auc_score(y_true, scores)), 4),
        "precision": round(float(precision_score(y_true, pred, zero_division=0)), 4),
        "recall": round(float(recall_score(y_true, pred, zero_division=0)), 4),
        "true_positives": int(tp),
        "false_positives": int(fp),
        "false_negatives": int(fn),
        "true_negatives": int(tn),
    }


def chart_pr_curves(results, y_test, path):
    fig, ax = plt.subplots(figsize=(7, 5))
    colors = ["#e76f51", "#264653"]
    for (name, info), color in zip(results.items(), colors):
        p, r, _ = precision_recall_curve(y_test, info["test_scores"])
        ax.plot(r, p, label=f"{name} (PR-AUC {info['test']['pr_auc']:.2f})", color=color, linewidth=2)
    ax.axhline(y_test.mean(), color="gray", linestyle="--", linewidth=1, label="Random guessing")
    ax.set_xlabel("Recall (share of fraud caught)")
    ax.set_ylabel("Precision (share of alerts that are real)")
    ax.set_title("Precision-recall curve on the test set", loc="left", fontweight="bold")
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def chart_confusion(metrics, name, path):
    matrix = np.array([
        [metrics["true_negatives"], metrics["false_positives"]],
        [metrics["false_negatives"], metrics["true_positives"]],
    ])
    fig, ax = plt.subplots(figsize=(5, 4.5))
    ax.imshow(matrix, cmap="Blues")
    labels = [["Legit, allowed", "Legit, flagged\n(false alarm)"],
              ["Fraud, missed", "Fraud, caught"]]
    for i in range(2):
        for j in range(2):
            color = "white" if matrix[i, j] > matrix.max() / 2 else "black"
            ax.text(j, i, f"{matrix[i, j]:,}\n{labels[i][j]}", ha="center", va="center", color=color, fontsize=10)
    ax.set_xticks([0, 1], ["Predicted legit", "Predicted fraud"])
    ax.set_yticks([0, 1], ["Actually legit", "Actually fraud"])
    ax.set_title(f"{name}: test-set outcomes", loc="left", fontweight="bold", fontsize=11)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def chart_importance(pipeline, X_test, y_test, path):
    result = permutation_importance(
        pipeline, X_test, y_test, scoring="average_precision", n_repeats=5, random_state=SEED, n_jobs=1
    )
    order = np.argsort(result.importances_mean)
    names = np.array(FEATURES)[order]
    values = result.importances_mean[order]
    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.barh(names, values, xerr=result.importances_std[order], color="#2a9d8f")
    ax.set_xlabel("Drop in PR-AUC when the feature is shuffled")
    ax.set_title("What drives the fraud score", loc="left", fontweight="bold")
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return dict(zip(names[::-1].tolist(), np.round(values[::-1], 4).tolist()))


def run(data_path, out_dir) -> dict:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)

    df = add_features(pd.read_csv(data_path))
    X, y = df[FEATURES], df[TARGET]

    # 60% train / 20% validation / 20% test, stratified so each has some fraud.
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, stratify=y, random_state=SEED)
    X_fit, X_val, y_fit, y_val = train_test_split(
        X_train, y_train, test_size=0.25, stratify=y_train, random_state=SEED
    )

    results = {}
    for name, pipeline in candidate_models().items():
        pipeline.fit(X_fit, y_fit)
        val_scores = pipeline.predict_proba(X_val)[:, 1]
        threshold = best_f1_threshold(y_val, val_scores)
        test_scores = pipeline.predict_proba(X_test)[:, 1]
        results[name] = {
            "pipeline": pipeline,
            "threshold": threshold,
            "val_pr_auc": average_precision_score(y_val, val_scores),
            "test": evaluate(y_test, test_scores, threshold),
            "test_scores": test_scores,
        }

    best_name = max(results, key=lambda n: results[n]["val_pr_auc"])  # chosen on validation only
    best = results[best_name]

    # Refit the winner on train+validation so it learns from as much data as possible.
    final = candidate_models()[best_name]
    final.fit(X_train, y_train)
    joblib.dump({"pipeline": final, "threshold": best["threshold"], "features": FEATURES}, out / "model.joblib")

    chart_pr_curves(results, y_test, out / "pr_curve.png")
    chart_confusion(best["test"], best_name, out / "confusion_matrix.png")
    importance = chart_importance(best["pipeline"], X_test, y_test, out / "feature_importance.png")

    summary = {
        "rows": int(len(df)),
        "fraud_rate": round(float(y.mean()), 4),
        "selected_model": best_name,
        "models": {n: {"validation_pr_auc": round(float(r["val_pr_auc"]), 4), "test": r["test"]} for n, r in results.items()},
        "feature_importance": importance,
    }
    (out / "metrics.json").write_text(json.dumps(summary, indent=2))
    return summary


def main():
    parser = argparse.ArgumentParser(description="Train fraud detection models.")
    parser.add_argument("--data", default="transactions.csv")
    parser.add_argument("--out", default="artifacts")
    args = parser.parse_args()

    summary = run(args.data, args.out)
    print(f"Data: {summary['rows']:,} transactions, {100 * summary['fraud_rate']:.2f}% fraud\n")
    for name, info in summary["models"].items():
        t = info["test"]
        mark = "  <- selected" if name == summary["selected_model"] else ""
        print(f"{name}{mark}")
        print(f"  Test PR-AUC {t['pr_auc']:.3f} | ROC-AUC {t['roc_auc']:.3f}")
        print(f"  At threshold {t['threshold']:.3f}: precision {t['precision']:.2f}, recall {t['recall']:.2f}")
        print(f"  Caught {t['true_positives']} fraud, missed {t['false_negatives']}, false alarms {t['false_positives']}\n")
    print("Top features:", ", ".join(list(summary["feature_importance"])[:4]))
    print(f"Saved model, metrics and charts to: {Path(args.out).resolve()}")


if __name__ == "__main__":
    main()
