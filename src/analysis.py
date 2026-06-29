from __future__ import annotations

import argparse
import os
from pathlib import Path

import joblib
import pandas as pd

from src.config import FIGURES_DIR, LABEL_NAMES, MODELS_DIR, PREDICTIONS_DIR, RESULTS_DIR
from src.utils import ensure_dir, read_json


def write_results_table(metrics_path: Path = RESULTS_DIR / "metrics.json") -> Path:
    metrics = read_json(metrics_path)
    rows = []
    for model_name, payload in metrics.items():
        row = {"model": model_name}
        if "validation" in payload:
            row["val_accuracy"] = payload["validation"]["accuracy"]
            row["val_macro_f1"] = payload["validation"]["macro_f1"]
        if "test" in payload:
            row["test_accuracy"] = payload["test"]["accuracy"]
            row["test_macro_f1"] = payload["test"]["macro_f1"]
        rows.append(row)
    table = pd.DataFrame(rows).sort_values("model")
    out_path = RESULTS_DIR / "results_table.csv"
    table.to_csv(out_path, index=False)
    return out_path


def write_tfidf_features(top_k: int = 20) -> Path | None:
    model_path = MODELS_DIR / "tfidf_logreg.joblib"
    if not model_path.exists():
        print(f"Skipping TF-IDF feature table; missing {model_path}")
        return None
    pipeline = joblib.load(model_path)
    vectorizer = pipeline.named_steps["tfidf"]
    clf = pipeline.named_steps["logreg"]
    features = vectorizer.get_feature_names_out()
    rows = []
    for class_id, class_name in enumerate(LABEL_NAMES):
        weights = clf.coef_[class_id]
        top_indices = weights.argsort()[-top_k:][::-1]
        for rank, idx in enumerate(top_indices, start=1):
            rows.append(
                {
                    "class": class_name,
                    "rank": rank,
                    "feature": features[idx],
                    "weight": float(weights[idx]),
                }
            )
    out_path = RESULTS_DIR / "tfidf_top_features.csv"
    pd.DataFrame(rows).to_csv(out_path, index=False)
    return out_path


def write_error_sample(model_name: str, n: int = 25) -> Path:
    pred_path = PREDICTIONS_DIR / f"{model_name}_predictions.csv"
    if not pred_path.exists():
        raise FileNotFoundError(f"Missing prediction file: {pred_path}")
    df = pd.read_csv(pred_path)
    errors = df[df["gold"] != df["pred"]].copy()
    errors["confusion"] = errors["gold_name"] + " -> " + errors["pred_name"]
    errors = errors.sort_values(["confusion", "text"]).head(n)
    errors["error_category"] = ""
    errors["notes"] = ""
    out_path = RESULTS_DIR / "error_analysis.csv"
    errors.to_csv(out_path, index=False)
    return out_path


def plot_confusion_matrix(model_name: str) -> Path | None:
    metrics_path = RESULTS_DIR / "metrics.json"
    if not metrics_path.exists():
        print("Skipping confusion matrix; metrics.json is missing.")
        return None
    metrics = read_json(metrics_path)
    payload = metrics.get(model_name)
    if not payload or "test" not in payload:
        print(f"Skipping confusion matrix; no test metrics for {model_name}.")
        return None
    try:
        ensure_dir(RESULTS_DIR / "matplotlib-cache")
        os.environ.setdefault("MPLCONFIGDIR", str(RESULTS_DIR / "matplotlib-cache"))
        import matplotlib.pyplot as plt
        import seaborn as sns
    except ImportError:
        print("Skipping confusion matrix plot; matplotlib/seaborn unavailable.")
        return None

    cm = payload["test"]["confusion_matrix"]
    fig, ax = plt.subplots(figsize=(6, 5))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=LABEL_NAMES, yticklabels=LABEL_NAMES, ax=ax)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Gold")
    ax.set_title(f"Confusion matrix: {model_name}")
    fig.tight_layout()
    ensure_dir(FIGURES_DIR)
    out_path = FIGURES_DIR / f"{model_name}_confusion_matrix.png"
    fig.savefig(out_path, dpi=200)
    plt.close(fig)
    return out_path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate final-project analysis artifacts.")
    parser.add_argument("--error-model", default="distilbert_finetuned")
    parser.add_argument("--error-count", type=int, default=25)
    parser.add_argument("--confusion-model", default="distilbert_finetuned")
    parser.add_argument("--plot-confusion", action="store_true", help="Also write a PNG confusion matrix.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if (RESULTS_DIR / "metrics.json").exists():
        print(f"wrote {write_results_table()}")
        maybe_features = write_tfidf_features()
        if maybe_features:
            print(f"wrote {maybe_features}")
        if args.plot_confusion:
            maybe_plot = plot_confusion_matrix(args.confusion_model)
            if maybe_plot:
                print(f"wrote {maybe_plot}")
    pred_path = PREDICTIONS_DIR / f"{args.error_model}_predictions.csv"
    if pred_path.exists():
        print(f"wrote {write_error_sample(args.error_model, n=args.error_count)}")
    else:
        print(f"Skipping error sample; missing {pred_path}")


if __name__ == "__main__":
    main()
