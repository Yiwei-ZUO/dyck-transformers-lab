from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from sklearn.metrics import accuracy_score, confusion_matrix

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from dyck_transformers.baseline import is_dyck
from dyck_transformers.config import DATA_DIR
from dyck_transformers.data import load_examples


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--split", default="ood.csv")
    args = p.parse_args()
    examples = load_examples(DATA_DIR / args.split)
    gold = [ex.is_error for ex in examples]
    pred = [0 if is_dyck(ex.input_text) else 1 for ex in examples]
    print(json.dumps({"accuracy": accuracy_score(gold, pred), "confusion_matrix": confusion_matrix(gold, pred).tolist()}, indent=2))


if __name__ == "__main__":
    main()
