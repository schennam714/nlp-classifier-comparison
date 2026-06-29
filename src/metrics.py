from __future__ import annotations

from pathlib import Path
from typing import Iterable, Sequence

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_recall_fscore_support

from src.config import ID_TO_LABEL, LABEL_NAMES, PREDICTIONS_DIR, RESULTS_DIR
from src.utils import ensure_dir, read_json, write_json


def compute_metrics(
    y_true: Sequence[int],
    y_pred: Sequence[int],
    labels: Sequence[int] = (0, 1, 2, 3),
    label_names: Sequence[str] = LABEL_NAMES,
) -> dict:
    y_true_arr = np.asarray(y_true)
    y_pred_arr = np.asarray(y_pred)
    precision, recall, f1, support = precision_recall_fscore_support(
        y_true_arr,
        y_pred_arr,
        labels=list(labels),
        zero_division=0,
    )
    per_class = {}
    for i, label in enumerate(labels):
        name = label_names[i]
        per_class[name] = {
            "precision": float(precision[i]),
            "recall": float(recall[i]),
            "f1": float(f1[i]),
            "support": int(support[i]),
        }

    cm = confusion_matrix(y_true_arr, y_pred_arr, labels=list(labels))
    return {
        "accuracy": float(accuracy_score(y_true_arr, y_pred_arr)),
        "macro_f1": float(f1_score(y_true_arr, y_pred_arr, labels=list(labels), average="macro", zero_division=0)),
        "per_class": per_class,
        "confusion_matrix": cm.astype(int).tolist(),
    }


def save_prediction_csv(
    model_name: str,
    texts: Iterable[str],
    y_true: Sequence[int],
    y_pred: Sequence[int],
    confidences: Sequence[float] | None = None,
    output_dir: Path = PREDICTIONS_DIR,
) -> Path:
    ensure_dir(output_dir)
    y_true_list = [int(x) for x in y_true]
    y_pred_list = [int(x) for x in y_pred]
    df = pd.DataFrame(
        {
            "text": list(texts),
            "gold": y_true_list,
            "gold_name": [ID_TO_LABEL[y] for y in y_true_list],
            "pred": y_pred_list,
            "pred_name": [ID_TO_LABEL[y] for y in y_pred_list],
        }
    )
    if confidences is not None:
        df["confidence"] = [float(x) for x in confidences]
    path = output_dir / f"{model_name}_predictions.csv"
    df.to_csv(path, index=False)
    return path


def update_metrics_file(model_name: str, metrics: dict, metrics_path: Path = RESULTS_DIR / "metrics.json") -> None:
    if metrics_path.exists():
        all_metrics = read_json(metrics_path)
    else:
        all_metrics = {}
    all_metrics[model_name] = metrics
    write_json(all_metrics, metrics_path)


def print_metric_summary(model_name: str, metrics: dict) -> None:
    print(f"{model_name}: accuracy={metrics['accuracy']:.4f} macro_f1={metrics['macro_f1']:.4f}")
