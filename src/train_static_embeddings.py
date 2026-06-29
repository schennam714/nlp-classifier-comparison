from __future__ import annotations

import argparse
import os

import joblib
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from src.config import DATA_DIR, MODELS_DIR, SEED
from src.data import load_all_splits
from src.metrics import compute_metrics, print_metric_summary, save_prediction_csv, update_metrics_file
from src.text_utils import basic_word_tokenize
from src.utils import ensure_dir, set_seed


MODEL_NAME = "glove_avg_logreg"


def load_vectors(name: str):
    os.environ.setdefault("GENSIM_DATA_DIR", str(DATA_DIR / "gensim-data"))
    try:
        import gensim.downloader as api
    except ImportError as exc:
        raise RuntimeError("Install `gensim` before running the static embedding model.") from exc
    print(f"Loading pretrained embeddings: {name}")
    return api.load(name)


def featurize_texts(texts, vectors, dim: int) -> np.ndarray:
    features = np.zeros((len(texts), dim), dtype=np.float32)
    for i, text in enumerate(texts):
        vecs = []
        for token in basic_word_tokenize(text):
            if token in vectors:
                vecs.append(vectors[token])
        if vecs:
            features[i] = np.mean(vecs, axis=0)
    return features


def train(embedding_name: str, c: float) -> None:
    set_seed(SEED)
    train_df, val_df, test_df = load_all_splits()
    vectors = load_vectors(embedding_name)
    dim = int(vectors.vector_size)

    x_train = featurize_texts(train_df["text"].tolist(), vectors, dim)
    x_val = featurize_texts(val_df["text"].tolist(), vectors, dim)
    x_test = featurize_texts(test_df["text"].tolist(), vectors, dim)

    scaler = StandardScaler()
    x_train = scaler.fit_transform(x_train)
    x_val = scaler.transform(x_val)
    x_test = scaler.transform(x_test)

    clf = LogisticRegression(C=c, max_iter=1000, random_state=SEED, n_jobs=1, solver="lbfgs")
    clf.fit(x_train, train_df["label"])

    val_pred = clf.predict(x_val)
    test_pred = clf.predict(x_test)
    test_proba = clf.predict_proba(x_test)
    confidences = np.max(test_proba, axis=1)

    val_metrics = compute_metrics(val_df["label"], val_pred)
    test_metrics = compute_metrics(test_df["label"], test_pred)
    metrics = {"validation": val_metrics, "test": test_metrics, "config": {"embedding_name": embedding_name, "C": c}}

    update_metrics_file(MODEL_NAME, metrics)
    save_prediction_csv(MODEL_NAME, test_df["text"], test_df["label"], test_pred, confidences)

    ensure_dir(MODELS_DIR)
    joblib.dump({"scaler": scaler, "classifier": clf, "embedding_name": embedding_name}, MODELS_DIR / f"{MODEL_NAME}.joblib")
    print_metric_summary(f"{MODEL_NAME} validation", val_metrics)
    print_metric_summary(f"{MODEL_NAME} test", test_metrics)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train averaged pretrained GloVe classifier on AG News.")
    parser.add_argument("--embedding-name", default="glove-wiki-gigaword-100")
    parser.add_argument("--C", type=float, default=4.0)
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    train(embedding_name=args.embedding_name, c=args.C)
