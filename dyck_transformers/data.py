from __future__ import annotations

import csv
import random
from dataclasses import dataclass
from pathlib import Path

import torch
from torch.utils.data import Dataset

from .config import (
    CLS_ID,
    ERROR_TO_ID,
    LABEL_TO_ID,
    OK_ID,
    OPENERS,
    OPEN_TO_CLOSE,
    PAD_ID,
    PAIRS,
    SEP_ID,
    TOKEN_TO_ID,
)


@dataclass
class Example:
    clean: str
    corrupted: str
    input_text: str
    is_error: int
    error_type: str
    max_depth: int
    length: int
    error_pos: int
    labels: list[str]


def max_depth(text: str) -> int:
    depth = 0
    best = 0
    for ch in text:
        if ch in OPENERS:
            depth += 1
            best = max(best, depth)
        else:
            depth -= 1
    return best


def prefix_depths(text: str) -> list[int]:
    depth = 0
    out = []
    for ch in text:
        if ch in OPENERS:
            depth += 1
        else:
            depth -= 1
        out.append(depth)
    return out


def matched_pairs(text: str) -> list[tuple[int, int]]:
    stack: list[tuple[str, int]] = []
    pairs: list[tuple[int, int]] = []
    for i, ch in enumerate(text):
        if ch in OPENERS:
            stack.append((ch, i))
        elif stack and OPEN_TO_CLOSE[stack[-1][0]] == ch:
            _, j = stack.pop()
            pairs.append((j, i))
    return pairs


def generate_dyck(length: int, max_depth_limit: int, k: int = 2) -> str | None:
    assert length % 2 == 0
    stack: list[tuple[str, str]] = []
    result: list[str] = []
    depth = 0
    for step in range(length):
        remaining = length - step
        must_close = len(stack) == remaining
        can_open = depth < max_depth_limit and remaining > len(stack) + 1
        choices = []
        if can_open and not must_close:
            choices.append("open")
        if stack:
            choices.append("close")
        if not choices:
            return None
        if random.choice(choices) == "open":
            pair = random.choice(PAIRS[:k])
            stack.append(pair)
            result.append(pair[0])
            depth += 1
        else:
            pair = stack.pop()
            result.append(pair[1])
            depth = len(stack)
    return "".join(result) if not stack else None


def sample_clean(length_min: int, length_max: int, depth_values: set[int]) -> str:
    for _ in range(10000):
        length = random.randrange(length_min + length_min % 2, length_max + 1, 2)
        limit = max(depth_values)
        text = generate_dyck(length, limit)
        if text is not None and max_depth(text) in depth_values:
            return text
    raise RuntimeError("Could not sample a Dyck string with the requested constraints.")


def corrupt(text: str, error_type: str) -> tuple[str, int, list[str]]:
    labels = ["OK"] * len(text)
    if error_type == "E1":
        positions = [i for i, ch in enumerate(text) if ch not in OPENERS]
        pos = random.choice(positions)
        corrupted = text[:pos] + text[pos + 1 :]
        labels = ["OK"] * len(corrupted)
        label_pos = min(pos, len(corrupted) - 1)
        labels[label_pos] = f"INSERT_{text[pos]}"
        return corrupted, pos, labels
    if error_type == "E2":
        pos = random.randrange(len(text) + 1)
        tok = random.choice(["(", "["])
        labels = labels[:pos] + ["DELETE"] + labels[pos:]
        return text[:pos] + tok + text[pos:], pos, labels
    if error_type == "E3":
        positions = [i for i, ch in enumerate(text) if ch in ")]"]
        pos = random.choice(positions)
        wrong = "]" if text[pos] == ")" else ")"
        labels[pos] = f"REPLACE_{text[pos]}"
        return text[:pos] + wrong + text[pos + 1 :], pos, labels
    if error_type == "E4":
        pos = 0
        tok = random.choice([")", "]"])
        labels = ["DELETE"] + labels
        return tok + text, pos, labels
    raise ValueError(error_type)


def make_example(length_min: int, length_max: int, depth_values: set[int], error_type: str) -> Example:
    clean = sample_clean(length_min, length_max, depth_values)
    if error_type == "none":
        input_text = clean
        labels = ["OK"] * len(clean)
        error_pos = -1
    else:
        input_text, error_pos, labels = corrupt(clean, error_type)
    return Example(
        clean=clean,
        corrupted=input_text if error_type != "none" else "",
        input_text=input_text,
        is_error=int(error_type != "none"),
        error_type=error_type,
        max_depth=max_depth(clean),
        length=len(input_text),
        error_pos=error_pos,
        labels=labels,
    )


def generate_split(size: int, length_min: int, length_max: int, depth_values: set[int], balanced: bool) -> list[Example]:
    examples = []
    if balanced:
        # Balance the binary detection classes: 50% correct strings and 50%
        # corrupted strings. The four corruption types are balanced within the
        # corrupted half.
        n_clean = size // 2
        n_corrupt = size - n_clean
        classes = ["none"] * n_clean + [f"E{(i % 4) + 1}" for i in range(n_corrupt)]
    else:
        classes = ["none", "E1", "E2", "E3", "E4"]
        classes = [random.choice(classes) for _ in range(size)]
    for i in range(size):
        error_type = classes[i]
        examples.append(make_example(length_min, length_max, depth_values, error_type))
    random.shuffle(examples)
    return examples


def save_examples(path: Path, examples: list[Example]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=["clean", "corrupted", "input_text", "is_error", "error_type", "max_depth", "length", "error_pos", "labels"],
        )
        writer.writeheader()
        for ex in examples:
            row = ex.__dict__.copy()
            row["labels"] = " ".join(ex.labels)
            writer.writerow(row)


def load_examples(path: Path) -> list[Example]:
    out = []
    with path.open() as f:
        for row in csv.DictReader(f):
            out.append(
                Example(
                    clean=row["clean"],
                    corrupted=row["corrupted"],
                    input_text=row["input_text"],
                    is_error=int(row["is_error"]),
                    error_type=row["error_type"],
                    max_depth=int(row["max_depth"]),
                    length=int(row["length"]),
                    error_pos=int(row["error_pos"]),
                    labels=row["labels"].split(),
                )
            )
    return out


def encode(text: str, max_len: int = 80) -> tuple[list[int], list[int]]:
    ids = [CLS_ID] + [TOKEN_TO_ID[ch] for ch in text] + [SEP_ID]
    ids = ids[:max_len]
    mask = [1] * len(ids)
    ids += [PAD_ID] * (max_len - len(ids))
    mask += [0] * (max_len - len(mask))
    return ids, mask


class DyckDataset(Dataset):
    def __init__(self, examples: list[Example], max_len: int = 80):
        self.examples = examples
        self.max_len = max_len

    def __len__(self) -> int:
        return len(self.examples)

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor | str | int]:
        ex = self.examples[idx]
        ids, mask = encode(ex.input_text, self.max_len)
        lab = [OK_ID] + [LABEL_TO_ID[x] for x in ex.labels[: self.max_len - 2]] + [OK_ID]
        lab += [-100] * (self.max_len - len(lab))
        return {
            "input_ids": torch.tensor(ids),
            "attention_mask": torch.tensor(mask, dtype=torch.bool),
            "is_error": torch.tensor(ex.is_error),
            "error_type": ERROR_TO_ID[ex.error_type],
            "correction_labels": torch.tensor(lab),
            "max_depth": torch.tensor(ex.max_depth, dtype=torch.float32),
            "length": torch.tensor(ex.length),
            "text": ex.input_text,
            "clean": ex.clean,
        }
