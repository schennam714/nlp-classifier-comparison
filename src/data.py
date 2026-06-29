from __future__ import annotations

import argparse
from pathlib import Path
from typing import Iterable

import pandas as pd

from src.config import (
    ID_TO_LABEL,
    LABEL_NAMES,
    PROCESSED_DIR,
    SEED,
    TEST_PER_CLASS,
    TRAIN_PER_CLASS,
    VAL_PER_CLASS,
)
from src.utils import ensure_dir, set_seed, write_json


SPLIT_FILES = {
    "train": PROCESSED_DIR / "train.csv",
    "val": PROCESSED_DIR / "val.csv",
    "test": PROCESSED_DIR / "test.csv",
}


def _records_to_frame(records: Iterable[dict], source_split: str) -> pd.DataFrame:
    rows = []
    for idx, record in enumerate(records):
        label = int(record["label"])
        rows.append(
            {
                "source_split": source_split,
                "source_index": idx,
                "text": str(record["text"]).replace("\n", " ").strip(),
                "label": label,
                "label_name": ID_TO_LABEL[label],
            }
        )
    return pd.DataFrame(rows)


def stratified_take(df: pd.DataFrame, per_class: int, seed: int, offset: int = 0) -> pd.DataFrame:
    pieces = []
    for label in range(len(LABEL_NAMES)):
        group = df[df["label"] == label].sample(frac=1.0, random_state=seed + label).reset_index(drop=True)
        end = offset + per_class
        if len(group) < end:
            raise ValueError(f"Need {end} examples for label {label}, found {len(group)}")
        pieces.append(group.iloc[offset:end])
    out = pd.concat(pieces, ignore_index=True)
    return out.sample(frac=1.0, random_state=seed).reset_index(drop=True)


def create_splits(seed: int = SEED) -> dict[str, pd.DataFrame]:
    set_seed(seed)
    try:
        from datasets import load_dataset
    except ImportError as exc:
        raise RuntimeError("Install the `datasets` package before preparing AG News splits.") from exc

    dataset = load_dataset("ag_news")
    train_source = _records_to_frame(dataset["train"], "train")
    test_source = _records_to_frame(dataset["test"], "test")

    train = stratified_take(train_source, TRAIN_PER_CLASS, seed=seed, offset=0)
    val = stratified_take(train_source, VAL_PER_CLASS, seed=seed, offset=TRAIN_PER_CLASS)
    test = stratified_take(test_source, TEST_PER_CLASS, seed=seed, offset=0)

    for name, frame in (("train", train), ("val", val), ("test", test)):
        frame.insert(0, "split", name)
        frame.insert(0, "example_id", [f"{name}-{i:05d}" for i in range(len(frame))])
    return {"train": train, "val": val, "test": test}


def save_splits(splits: dict[str, pd.DataFrame]) -> None:
    ensure_dir(PROCESSED_DIR)
    for split, frame in splits.items():
        frame.to_csv(SPLIT_FILES[split], index=False)
    metadata = {
        "dataset": "ag_news",
        "seed": SEED,
        "labels": LABEL_NAMES,
        "sizes": {split: int(len(frame)) for split, frame in splits.items()},
        "per_class": {
            split: {ID_TO_LABEL[int(k)]: int(v) for k, v in frame["label"].value_counts().sort_index().items()}
            for split, frame in splits.items()
        },
    }
    write_json(metadata, PROCESSED_DIR / "metadata.json")


def ensure_splits(force: bool = False, seed: int = SEED) -> dict[str, Path]:
    if force or not all(path.exists() for path in SPLIT_FILES.values()):
        splits = create_splits(seed=seed)
        save_splits(splits)
    return SPLIT_FILES


def load_split(split: str) -> pd.DataFrame:
    if split not in SPLIT_FILES:
        raise ValueError(f"Unknown split {split!r}; expected one of {sorted(SPLIT_FILES)}")
    ensure_splits()
    return pd.read_csv(SPLIT_FILES[split])


def load_all_splits() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    return load_split("train"), load_split("val"), load_split("test")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Prepare deterministic AG News splits.")
    parser.add_argument("--force", action="store_true", help="Regenerate processed split CSVs.")
    parser.add_argument("--seed", type=int, default=SEED)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    paths = ensure_splits(force=args.force, seed=args.seed)
    for split, path in paths.items():
        frame = pd.read_csv(path)
        counts = frame["label_name"].value_counts().sort_index().to_dict()
        print(f"{split}: {len(frame)} rows at {path}")
        print(f"  {counts}")


if __name__ == "__main__":
    main()
