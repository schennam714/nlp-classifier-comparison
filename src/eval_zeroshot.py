from __future__ import annotations

import argparse

import torch

from src.config import MAX_LENGTH
from src.data import load_split
from src.metrics import compute_metrics, print_metric_summary, save_prediction_csv, update_metrics_file
from src.utils import set_seed


MODEL_NAME = "zeroshot_distilbert_mnli"
CANDIDATE_LABELS = [
    "world politics and international news",
    "sports",
    "business and finance",
    "science and technology",
]
LABEL_TO_ID = {label: idx for idx, label in enumerate(CANDIDATE_LABELS)}
HYPOTHESIS_TEMPLATE = "This news article is about {}."


def batched(items, batch_size: int):
    for i in range(0, len(items), batch_size):
        yield items[i : i + batch_size]


def evaluate(args: argparse.Namespace) -> None:
    set_seed(args.seed)
    try:
        from transformers import pipeline
    except ImportError as exc:
        raise RuntimeError("Install `transformers` before running zero-shot evaluation.") from exc

    test_df = load_split("test")
    texts = test_df["text"].tolist()
    y_true = test_df["label"].astype(int).tolist()
    device = 0 if torch.cuda.is_available() and not args.cpu else -1

    clf = pipeline("zero-shot-classification", model=args.model_name, device=device)
    y_pred, confidences = [], []
    for batch in batched(texts, args.batch_size):
        outputs = clf(
            batch,
            candidate_labels=CANDIDATE_LABELS,
            hypothesis_template=HYPOTHESIS_TEMPLATE,
            truncation=True,
            max_length=args.max_length,
        )
        if isinstance(outputs, dict):
            outputs = [outputs]
        for output in outputs:
            top_label = output["labels"][0]
            y_pred.append(LABEL_TO_ID[top_label])
            confidences.append(float(output["scores"][0]))

    metrics = compute_metrics(y_true, y_pred)
    metrics = {
        "test": metrics,
        "config": {
            "model_name": args.model_name,
            "candidate_labels": CANDIDATE_LABELS,
            "hypothesis_template": HYPOTHESIS_TEMPLATE,
            "max_length": args.max_length,
        },
    }
    update_metrics_file(MODEL_NAME, metrics)
    save_prediction_csv(MODEL_NAME, texts, y_true, y_pred, confidences)
    print_metric_summary(f"{MODEL_NAME} test", metrics["test"])


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run zero-shot AG News classification.")
    parser.add_argument("--model-name", default="typeform/distilbert-base-uncased-mnli")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--max-length", type=int, default=MAX_LENGTH)
    parser.add_argument("--seed", type=int, default=371)
    parser.add_argument("--cpu", action="store_true")
    return parser.parse_args()


if __name__ == "__main__":
    evaluate(parse_args())
