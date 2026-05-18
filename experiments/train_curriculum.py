from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch
from sklearn.metrics import accuracy_score
from torch import nn
from torch.utils.data import DataLoader
from tqdm import tqdm

from dyck_transformers.config import DATA_DIR, RUNS_DIR, ModelConfig
from dyck_transformers.data import DyckDataset, generate_split, load_examples
from dyck_transformers.model import DyckTransformer


def device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def eval_acc(model, examples, dev):
    loader = DataLoader(DyckDataset(examples), batch_size=128)
    y, p = [], []
    model.eval()
    with torch.no_grad():
        for batch in loader:
            logits = model(batch["input_ids"].to(dev), batch["attention_mask"].to(dev))["detect_logits"]
            y.extend(batch["is_error"].tolist())
            p.extend(logits.argmax(-1).cpu().tolist())
    return accuracy_score(y, p)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--examples-per-depth", type=int, default=10000)
    p.add_argument("--epochs-per-depth", type=int, default=2)
    p.add_argument("--out", type=Path, default=RUNS_DIR / "curriculum")
    args = p.parse_args()

    dev = device()
    cfg = ModelConfig()
    model = DyckTransformer(cfg).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=1e-2)
    loss_fn = nn.CrossEntropyLoss()

    for depth in [1, 2, 3, 4]:
        examples = generate_split(args.examples_per_depth, 4, 40, set(range(1, depth + 1)), True)
        loader = DataLoader(DyckDataset(examples), batch_size=128, shuffle=True)
        for epoch in range(args.epochs_per_depth):
            model.train()
            for batch in tqdm(loader, desc=f"depth<= {depth}, epoch {epoch + 1}"):
                opt.zero_grad()
                logits = model(batch["input_ids"].to(dev), batch["attention_mask"].to(dev))["detect_logits"]
                loss = loss_fn(logits, batch["is_error"].to(dev))
                loss.backward()
                opt.step()

    ood = load_examples(DATA_DIR / "ood.csv")
    by_depth = {str(d): eval_acc(model, [ex for ex in ood if ex.max_depth == d], dev) for d in [5, 6, 7]}
    args.out.mkdir(parents=True, exist_ok=True)
    torch.save({"model": model.state_dict(), "config": cfg.__dict__}, args.out / "best.pt")
    (args.out / "metrics.json").write_text(json.dumps({"ood_by_depth": by_depth}, indent=2))
    print((args.out / "metrics.json").read_text())


if __name__ == "__main__":
    main()
