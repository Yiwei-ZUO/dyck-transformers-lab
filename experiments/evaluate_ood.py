from __future__ import annotations

import argparse
import json
import os
import sys
from collections import defaultdict
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", str(Path(".mplconfig").resolve()))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
from sklearn.metrics import accuracy_score
from torch.utils.data import DataLoader

from dyck_transformers.config import DATA_DIR, RUNS_DIR, ModelConfig
from dyck_transformers.data import DyckDataset, load_examples
from dyck_transformers.model import DyckTransformer


def device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def load_model(path: Path, dev: torch.device):
    ckpt = torch.load(path, map_location=dev)
    cfg = ModelConfig(**ckpt["config"])
    model = DyckTransformer(cfg).to(dev)
    model.load_state_dict(ckpt["model"])
    model.eval()
    return model


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", type=Path, default=RUNS_DIR / "detect" / "best.pt")
    p.add_argument("--split", type=Path, default=DATA_DIR / "ood.csv")
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--out", type=Path, default=RUNS_DIR / "ood")
    args = p.parse_args()

    dev = device()
    model = load_model(args.checkpoint, dev)
    examples = load_examples(args.split)
    loader = DataLoader(DyckDataset(examples), batch_size=args.batch_size)

    preds, gold = [], []
    with torch.no_grad():
        for batch in loader:
            logits = model(batch["input_ids"].to(dev), batch["attention_mask"].to(dev))["detect_logits"]
            preds.extend(logits.argmax(-1).cpu().tolist())
            gold.extend(batch["is_error"].tolist())

    by_depth = defaultdict(lambda: [[], []])
    by_len_bin = defaultdict(lambda: [[], []])
    for ex, y, p_ in zip(examples, gold, preds):
        by_depth[ex.max_depth][0].append(y)
        by_depth[ex.max_depth][1].append(p_)
        b = 10 * (len(ex.clean) // 10)
        by_len_bin[b][0].append(y)
        by_len_bin[b][1].append(p_)

    depth_acc = {str(k): accuracy_score(v[0], v[1]) for k, v in sorted(by_depth.items())}
    length_acc = {str(k): accuracy_score(v[0], v[1]) for k, v in sorted(by_len_bin.items())}
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "metrics.json").write_text(json.dumps({"overall": accuracy_score(gold, preds), "by_depth": depth_acc, "by_length_bin": length_acc}, indent=2))

    for name, values, xlabel in [("ood_by_depth", depth_acc, "maximum nesting depth"), ("ood_by_length", length_acc, "length bin")]:
        xs = list(values.keys())
        ys = list(values.values())
        plt.figure()
        plt.plot(xs, ys, marker="o")
        plt.ylim(0, 1.05)
        plt.xlabel(xlabel)
        plt.ylabel("accuracy")
        plt.tight_layout()
        plt.savefig(args.out / f"{name}.png", dpi=180)
        plt.close()
    print((args.out / "metrics.json").read_text())


if __name__ == "__main__":
    main()
