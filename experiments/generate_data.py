from __future__ import annotations

import argparse
import random
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from dyck_transformers.config import DATA_DIR
from dyck_transformers.data import generate_split, save_examples


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--train-size", type=int, default=50000)
    p.add_argument("--dev-size", type=int, default=5000)
    p.add_argument("--test-size", type=int, default=5000)
    p.add_argument("--ood-size", type=int, default=5000)
    p.add_argument("--seed", type=int, default=13)
    args = p.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)
    DATA_DIR.mkdir(exist_ok=True)

    specs = [
        ("train.csv", args.train_size, 4, 40, {1, 2, 3, 4}, True),
        ("dev.csv", args.dev_size, 4, 40, {1, 2, 3, 4}, True),
        ("test.csv", args.test_size, 4, 40, {1, 2, 3, 4}, True),
        ("ood.csv", args.ood_size, 40, 80, {5, 6, 7}, True),
    ]
    for name, size, lo, hi, depths, balanced in specs:
        examples = generate_split(size, lo, hi, depths, balanced)
        save_examples(DATA_DIR / name, examples)
        print(f"wrote {len(examples):>6} examples to {DATA_DIR / name}")


if __name__ == "__main__":
    main()
