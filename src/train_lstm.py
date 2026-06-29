from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass

import torch
from torch import nn
from torch.nn.utils.rnn import pack_padded_sequence
from torch.utils.data import DataLoader, Dataset

from src.config import MAX_LENGTH, MODELS_DIR, NUM_LABELS, SEED
from src.data import load_all_splits
from src.metrics import compute_metrics, print_metric_summary, save_prediction_csv, update_metrics_file
from src.text_utils import SimpleVocabTokenizer, build_vocab_from_texts, pad_sequences
from src.utils import ensure_dir, get_device, set_seed


MODEL_NAME = "lstm_scratch"


@dataclass
class LSTMConfig:
    max_length: int = MAX_LENGTH
    min_freq: int = 2
    max_vocab: int = 50000
    embed_dim: int = 128
    hidden_dim: int = 128
    num_layers: int = 1
    dropout: float = 0.2
    batch_size: int = 128
    epochs: int = 5
    lr: float = 1e-3
    clip_norm: float = 1.0
    bidirectional: bool = True


class NewsSequenceDataset(Dataset):
    def __init__(self, texts, labels, tokenizer: SimpleVocabTokenizer, max_length: int):
        self.texts = list(texts)
        self.labels = [int(x) for x in labels]
        self.tokenizer = tokenizer
        self.max_length = max_length

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, idx: int) -> dict:
        return {
            "ids": self.tokenizer.encode(self.texts[idx], max_length=self.max_length),
            "label": self.labels[idx],
            "text": self.texts[idx],
        }


def make_collate_fn(pad_id: int, max_length: int):
    def collate(batch):
        ids, lengths = pad_sequences([item["ids"] for item in batch], pad_id=pad_id, max_length=max_length)
        labels = torch.tensor([item["label"] for item in batch], dtype=torch.long)
        texts = [item["text"] for item in batch]
        return {"input_ids": ids, "lengths": lengths, "labels": labels, "texts": texts}

    return collate


class LSTMClassifier(nn.Module):
    def __init__(self, vocab_size: int, config: LSTMConfig, pad_id: int):
        super().__init__()
        self.config = config
        self.embedding = nn.Embedding(vocab_size, config.embed_dim, padding_idx=pad_id)
        lstm_dropout = config.dropout if config.num_layers > 1 else 0.0
        self.lstm = nn.LSTM(
            config.embed_dim,
            config.hidden_dim,
            num_layers=config.num_layers,
            dropout=lstm_dropout,
            bidirectional=config.bidirectional,
            batch_first=True,
        )
        out_dim = config.hidden_dim * (2 if config.bidirectional else 1)
        self.dropout = nn.Dropout(config.dropout)
        self.classifier = nn.Linear(out_dim, NUM_LABELS)

    def forward(self, input_ids: torch.Tensor, lengths: torch.Tensor) -> torch.Tensor:
        emb = self.dropout(self.embedding(input_ids))
        packed = pack_padded_sequence(emb, lengths.cpu(), batch_first=True, enforce_sorted=False)
        _, (h_n, _) = self.lstm(packed)
        if self.config.bidirectional:
            pooled = torch.cat([h_n[-2], h_n[-1]], dim=-1)
        else:
            pooled = h_n[-1]
        return self.classifier(self.dropout(pooled))


def evaluate(model: nn.Module, loader: DataLoader, device: str) -> tuple[dict, list[int], list[int], list[float], list[str]]:
    model.eval()
    y_true, y_pred, confs, texts = [], [], [], []
    with torch.no_grad():
        for batch in loader:
            input_ids = batch["input_ids"].to(device)
            lengths = batch["lengths"].to(device)
            labels = batch["labels"].to(device)
            logits = model(input_ids, lengths)
            probs = torch.softmax(logits, dim=-1)
            preds = probs.argmax(dim=-1)
            y_true.extend(labels.cpu().tolist())
            y_pred.extend(preds.cpu().tolist())
            confs.extend(probs.max(dim=-1).values.cpu().tolist())
            texts.extend(batch["texts"])
    return compute_metrics(y_true, y_pred), y_true, y_pred, confs, texts


def train(config: LSTMConfig, force_cpu: bool) -> None:
    set_seed(SEED)
    device = get_device(force_cpu=force_cpu)
    train_df, val_df, test_df = load_all_splits()
    tokenizer = build_vocab_from_texts(train_df["text"], min_freq=config.min_freq, max_vocab=config.max_vocab)
    collate_fn = make_collate_fn(tokenizer.pad_id, config.max_length)

    train_ds = NewsSequenceDataset(train_df["text"], train_df["label"], tokenizer, config.max_length)
    val_ds = NewsSequenceDataset(val_df["text"], val_df["label"], tokenizer, config.max_length)
    test_ds = NewsSequenceDataset(test_df["text"], test_df["label"], tokenizer, config.max_length)
    train_loader = DataLoader(train_ds, batch_size=config.batch_size, shuffle=True, collate_fn=collate_fn)
    val_loader = DataLoader(val_ds, batch_size=config.batch_size, shuffle=False, collate_fn=collate_fn)
    test_loader = DataLoader(test_ds, batch_size=config.batch_size, shuffle=False, collate_fn=collate_fn)

    model = LSTMClassifier(tokenizer.vocab_size, config, tokenizer.pad_id).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=config.lr)
    loss_fn = nn.CrossEntropyLoss()

    best_state = None
    best_val_f1 = -1.0
    history = []
    for epoch in range(1, config.epochs + 1):
        model.train()
        total_loss = 0.0
        steps = 0
        for batch in train_loader:
            input_ids = batch["input_ids"].to(device)
            lengths = batch["lengths"].to(device)
            labels = batch["labels"].to(device)
            logits = model(input_ids, lengths)
            loss = loss_fn(logits, labels)
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), config.clip_norm)
            optimizer.step()
            total_loss += float(loss.item())
            steps += 1
        val_metrics, *_ = evaluate(model, val_loader, device)
        avg_loss = total_loss / max(1, steps)
        history.append({"epoch": epoch, "train_loss": avg_loss, "validation": val_metrics})
        print(f"epoch {epoch:02d}: train_loss={avg_loss:.4f} val_macro_f1={val_metrics['macro_f1']:.4f}")
        if val_metrics["macro_f1"] > best_val_f1:
            best_val_f1 = val_metrics["macro_f1"]
            best_state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}

    if best_state is not None:
        model.load_state_dict(best_state)
    val_metrics, *_ = evaluate(model, val_loader, device)
    test_metrics, y_true, y_pred, confs, texts = evaluate(model, test_loader, device)

    metrics = {"validation": val_metrics, "test": test_metrics, "config": asdict(config), "history": history}
    update_metrics_file(MODEL_NAME, metrics)
    save_prediction_csv(MODEL_NAME, texts, y_true, y_pred, confs)

    ensure_dir(MODELS_DIR)
    torch.save(
        {
            "model_state": model.state_dict(),
            "config": asdict(config),
            "stoi": tokenizer.stoi,
            "itos": tokenizer.itos,
            "metrics": metrics,
        },
        MODELS_DIR / f"{MODEL_NAME}.pt",
    )
    print_metric_summary(f"{MODEL_NAME} validation", val_metrics)
    print_metric_summary(f"{MODEL_NAME} test", test_metrics)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train a from-scratch LSTM classifier on AG News.")
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--embed-dim", type=int, default=128)
    parser.add_argument("--hidden-dim", type=int, default=128)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--cpu", action="store_true")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    cfg = LSTMConfig(
        epochs=args.epochs,
        batch_size=args.batch_size,
        embed_dim=args.embed_dim,
        hidden_dim=args.hidden_dim,
        lr=args.lr,
    )
    train(cfg, force_cpu=args.cpu)
