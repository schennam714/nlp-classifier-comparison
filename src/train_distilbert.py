from __future__ import annotations

import argparse

import torch
from torch.utils.data import DataLoader, Dataset

from src.config import ID_TO_LABEL, LABEL_NAMES, MAX_LENGTH, MODELS_DIR, NUM_LABELS, SEED
from src.data import load_all_splits
from src.metrics import compute_metrics, print_metric_summary, save_prediction_csv, update_metrics_file
from src.utils import ensure_dir, get_device, set_seed


MODEL_NAME = "distilbert_finetuned"


class TextDataset(Dataset):
    def __init__(self, texts, labels):
        self.texts = list(texts)
        self.labels = [int(x) for x in labels]

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, idx: int) -> dict:
        return {"text": self.texts[idx], "label": self.labels[idx]}


def make_collate_fn(tokenizer, max_length: int):
    def collate(batch):
        texts = [item["text"] for item in batch]
        labels = torch.tensor([item["label"] for item in batch], dtype=torch.long)
        enc = tokenizer(texts, padding=True, truncation=True, max_length=max_length, return_tensors="pt")
        enc["labels"] = labels
        enc["texts"] = texts
        return enc

    return collate


@torch.no_grad()
def evaluate(model, loader: DataLoader, device: str):
    model.eval()
    y_true, y_pred, confs, texts = [], [], [], []
    total_loss = 0.0
    steps = 0
    for batch in loader:
        batch_texts = batch.pop("texts")
        labels = batch["labels"].to(device)
        inputs = {key: value.to(device) for key, value in batch.items()}
        outputs = model(**inputs)
        probs = torch.softmax(outputs.logits, dim=-1)
        preds = probs.argmax(dim=-1)
        y_true.extend(labels.cpu().tolist())
        y_pred.extend(preds.cpu().tolist())
        confs.extend(probs.max(dim=-1).values.cpu().tolist())
        texts.extend(batch_texts)
        total_loss += float(outputs.loss.item())
        steps += 1
    metrics = compute_metrics(y_true, y_pred)
    metrics["loss"] = total_loss / max(1, steps)
    return metrics, y_true, y_pred, confs, texts


def train(args: argparse.Namespace) -> None:
    set_seed(SEED)
    try:
        from transformers import AutoModelForSequenceClassification, AutoTokenizer, get_linear_schedule_with_warmup
    except ImportError as exc:
        raise RuntimeError("Install `transformers` before running DistilBERT fine-tuning.") from exc

    device = get_device(force_cpu=args.cpu)
    train_df, val_df, test_df = load_all_splits()
    tokenizer = AutoTokenizer.from_pretrained(args.model_name)
    model = AutoModelForSequenceClassification.from_pretrained(
        args.model_name,
        num_labels=NUM_LABELS,
        id2label=ID_TO_LABEL,
        label2id={name: idx for idx, name in enumerate(LABEL_NAMES)},
    ).to(device)

    collate_fn = make_collate_fn(tokenizer, args.max_length)
    train_loader = DataLoader(
        TextDataset(train_df["text"], train_df["label"]),
        batch_size=args.train_batch_size,
        shuffle=True,
        collate_fn=collate_fn,
    )
    val_loader = DataLoader(
        TextDataset(val_df["text"], val_df["label"]),
        batch_size=args.eval_batch_size,
        shuffle=False,
        collate_fn=collate_fn,
    )
    test_loader = DataLoader(
        TextDataset(test_df["text"], test_df["label"]),
        batch_size=args.eval_batch_size,
        shuffle=False,
        collate_fn=collate_fn,
    )

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    total_steps = len(train_loader) * args.epochs
    warmup_steps = int(total_steps * args.warmup_ratio)
    scheduler = get_linear_schedule_with_warmup(optimizer, num_warmup_steps=warmup_steps, num_training_steps=total_steps)

    best_state = None
    best_val_f1 = -1.0
    history = []
    for epoch in range(1, args.epochs + 1):
        model.train()
        total_loss = 0.0
        steps = 0
        for batch in train_loader:
            batch.pop("texts")
            inputs = {key: value.to(device) for key, value in batch.items()}
            outputs = model(**inputs)
            loss = outputs.loss
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), args.clip_norm)
            optimizer.step()
            scheduler.step()
            total_loss += float(loss.item())
            steps += 1
        train_loss = total_loss / max(1, steps)
        val_metrics, *_ = evaluate(model, val_loader, device)
        history.append({"epoch": epoch, "train_loss": train_loss, "validation": val_metrics})
        print(f"epoch {epoch:02d}: train_loss={train_loss:.4f} val_macro_f1={val_metrics['macro_f1']:.4f}")
        if val_metrics["macro_f1"] > best_val_f1:
            best_val_f1 = val_metrics["macro_f1"]
            best_state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}

    if best_state is not None:
        model.load_state_dict(best_state)
        model.to(device)

    val_metrics, *_ = evaluate(model, val_loader, device)
    test_metrics, y_true, y_pred, confs, texts = evaluate(model, test_loader, device)
    metrics = {
        "validation": val_metrics,
        "test": test_metrics,
        "config": {
            "model_name": args.model_name,
            "max_length": args.max_length,
            "epochs": args.epochs,
            "train_batch_size": args.train_batch_size,
            "eval_batch_size": args.eval_batch_size,
            "lr": args.lr,
            "weight_decay": args.weight_decay,
        },
        "history": history,
    }
    update_metrics_file(MODEL_NAME, metrics)
    save_prediction_csv(MODEL_NAME, texts, y_true, y_pred, confs)

    model_dir = ensure_dir(MODELS_DIR / MODEL_NAME)
    model.save_pretrained(model_dir)
    tokenizer.save_pretrained(model_dir)
    print_metric_summary(f"{MODEL_NAME} validation", val_metrics)
    print_metric_summary(f"{MODEL_NAME} test", test_metrics)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Fine-tune DistilBERT on AG News.")
    parser.add_argument("--model-name", default="distilbert-base-uncased")
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--train-batch-size", type=int, default=32)
    parser.add_argument("--eval-batch-size", type=int, default=64)
    parser.add_argument("--max-length", type=int, default=MAX_LENGTH)
    parser.add_argument("--lr", type=float, default=2e-5)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--warmup-ratio", type=float, default=0.06)
    parser.add_argument("--clip-norm", type=float, default=1.0)
    parser.add_argument("--cpu", action="store_true")
    return parser.parse_args()


if __name__ == "__main__":
    train(parse_args())
