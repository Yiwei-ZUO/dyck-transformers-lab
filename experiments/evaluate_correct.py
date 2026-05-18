from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch
from torch.utils.data import DataLoader

from dyck_transformers.config import DATA_DIR, RUNS_DIR, ModelConfig
from dyck_transformers.data import DyckDataset, load_examples
from dyck_transformers.model import DyckTransformer
from experiments.train_correct import evaluate


def device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", type=Path, default=RUNS_DIR / "correct" / "best.pt")
    p.add_argument("--split", type=Path, default=DATA_DIR / "test.csv")
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--out", type=Path, default=RUNS_DIR / "correct" / "eval_metrics.json")
    args = p.parse_args()

    dev = device()
    ckpt = torch.load(args.checkpoint, map_location=dev)
    cfg = ModelConfig(**ckpt["config"])
    model = DyckTransformer(cfg).to(dev)
    model.load_state_dict(ckpt["model"])
    loader = DataLoader(DyckDataset(load_examples(args.split)), batch_size=args.batch_size)
    metrics = evaluate(model, loader, dev)
    args.out.write_text(json.dumps({"test": metrics}, indent=2))
    print(json.dumps({"test": metrics}, indent=2))


if __name__ == "__main__":
    main()
