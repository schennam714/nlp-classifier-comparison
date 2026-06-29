from __future__ import annotations

import argparse

import joblib
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from src.config import MODELS_DIR, SEED
from src.data import load_all_splits
from src.metrics import compute_metrics, print_metric_summary, save_prediction_csv, update_metrics_file
from src.utils import ensure_dir, set_seed


MODEL_NAME = "tfidf_logreg"


def train(max_features: int, c: float) -> None:
    set_seed(SEED)
    train_df, val_df, test_df = load_all_splits()

    clf = Pipeline(
        steps=[
            (
                "tfidf",
                TfidfVectorizer(
                    lowercase=True,
                    ngram_range=(1, 2),
                    min_df=2,
                    max_features=max_features,
                    sublinear_tf=True,
                ),
            ),
            (
                "logreg",
                LogisticRegression(
                    C=c,
                    max_iter=1000,
                    n_jobs=1,
                    random_state=SEED,
                    solver="lbfgs",
                ),
            ),
        ]
    )
    clf.fit(train_df["text"], train_df["label"])

    val_pred = clf.predict(val_df["text"])
    test_pred = clf.predict(test_df["text"])
    test_proba = clf.predict_proba(test_df["text"])
    confidences = np.max(test_proba, axis=1)

    val_metrics = compute_metrics(val_df["label"], val_pred)
    test_metrics = compute_metrics(test_df["label"], test_pred)
    metrics = {"validation": val_metrics, "test": test_metrics, "config": {"max_features": max_features, "C": c}}

    update_metrics_file(MODEL_NAME, metrics)
    save_prediction_csv(MODEL_NAME, test_df["text"], test_df["label"], test_pred, confidences)

    ensure_dir(MODELS_DIR)
    joblib.dump(clf, MODELS_DIR / f"{MODEL_NAME}.joblib")
    print_metric_summary(f"{MODEL_NAME} validation", val_metrics)
    print_metric_summary(f"{MODEL_NAME} test", test_metrics)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train TF-IDF logistic regression on AG News.")
    parser.add_argument("--max-features", type=int, default=75000)
    parser.add_argument("--C", type=float, default=4.0)
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    train(max_features=args.max_features, c=args.C)
