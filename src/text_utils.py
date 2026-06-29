from __future__ import annotations

import re
from collections import Counter
from dataclasses import dataclass
from typing import Iterable, Sequence

import torch


TOKEN_SPLIT = re.compile(r"\w+|[^\w\s]")


def basic_word_tokenize(text: str) -> list[str]:
    return TOKEN_SPLIT.findall(text.lower())


@dataclass
class SimpleVocabTokenizer:
    stoi: dict[str, int]
    itos: list[str]
    pad_id: int = 0
    unk_id: int = 1

    @property
    def vocab_size(self) -> int:
        return len(self.itos)

    def encode(self, text: str, max_length: int | None = None) -> list[int]:
        ids = [self.stoi.get(tok, self.unk_id) for tok in basic_word_tokenize(text)]
        if max_length is not None:
            ids = ids[:max_length]
        return ids


def build_vocab_from_texts(texts: Iterable[str], min_freq: int = 2, max_vocab: int = 50000) -> SimpleVocabTokenizer:
    counter: Counter[str] = Counter()
    for text in texts:
        counter.update(basic_word_tokenize(text))
    itos = ["<pad>", "<unk>"]
    for token, count in counter.most_common():
        if count < min_freq:
            continue
        if token not in itos:
            itos.append(token)
        if len(itos) >= max_vocab:
            break
    stoi = {token: idx for idx, token in enumerate(itos)}
    return SimpleVocabTokenizer(stoi=stoi, itos=itos, pad_id=stoi["<pad>"], unk_id=stoi["<unk>"])


def pad_sequences(sequences: Sequence[Sequence[int]], pad_id: int = 0, max_length: int = 128) -> tuple[torch.Tensor, torch.Tensor]:
    if not sequences:
        raise ValueError("pad_sequences expects a non-empty batch.")
    batch_size = len(sequences)
    x = torch.full((batch_size, max_length), pad_id, dtype=torch.long)
    lengths = torch.zeros(batch_size, dtype=torch.long)
    for i, seq in enumerate(sequences):
        length = min(len(seq), max_length)
        lengths[i] = max(length, 1)
        if length > 0:
            x[i, :length] = torch.tensor(seq[:length], dtype=torch.long)
    return x, lengths
