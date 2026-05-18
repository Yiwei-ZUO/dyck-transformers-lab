from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch
import matplotlib.pyplot as plt
from sklearn.metrics import accuracy_score
from torch import nn
from torch.utils.data import DataLoader
from tqdm import tqdm

from dyck_transformers.config import DATA_DIR, RUNS_DIR, ModelConfig
from dyck_transformers.data import DyckDataset, load_examples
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
            p.extend(logits.argmax(-1).cpu().tolist())
            y.extend(batch["is_error"].tolist())
    return accuracy_score(y, p)


def plot_before_after(before: dict[str, float], after: dict[str, float], out_path: Path) -> None:
    depths = ["n5", "n6", "n7"]
    x = range(len(depths))
    width = 0.35

    plt.figure(figsize=(6.5, 4.2))
    plt.bar(
        [i - width / 2 for i in x],
        [before[d] for d in depths],
        width=width,
        label="before fine-tuning",
        color="#377eb8",
    )
    plt.bar(
        [i + width / 2 for i in x],
        [after[d] for d in depths],
        width=width,
        label="after fine-tuning",
        color="#4daf4a",
    )
    plt.xticks(list(x), ["n = 5", "n = 6", "n = 7"])
    plt.ylim(0, 1.05)
    plt.ylabel("accuracy")
    plt.xlabel("maximum nesting depth")
    plt.title("Effect of fine-tuning on n=5")
    plt.legend(fontsize=9, loc="lower right")
    plt.tight_layout()
    plt.savefig(out_path, dpi=200)
    plt.close()


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", type=Path, default=RUNS_DIR / "detect" / "best.pt")
    p.add_argument("--epochs", type=int, default=3)
    p.add_argument("--n5-size", type=int, default=500)
    p.add_argument("--out", type=Path, default=RUNS_DIR / "finetune_n5")
    args = p.parse_args()
    dev = device()
    ckpt = torch.load(args.checkpoint, map_location=dev)
    cfg = ModelConfig(**ckpt["config"])
    model = DyckTransformer(cfg).to(dev)
    model.load_state_dict(ckpt["model"])

    ood = load_examples(DATA_DIR / "ood.csv")
    n5_all = [ex for ex in ood if ex.max_depth == 5]
    n5_train = n5_all[: args.n5_size]
    n5_eval = n5_all[args.n5_size :]
    n6 = [ex for ex in ood if ex.max_depth == 6]
    n7 = [ex for ex in ood if ex.max_depth == 7]
    before = {"n5": eval_acc(model, n5_eval, dev), "n6": eval_acc(model, n6, dev), "n7": eval_acc(model, n7, dev)}

    loader = DataLoader(DyckDataset(n5_train), batch_size=64, shuffle=True)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=1e-2)
    loss_fn = nn.CrossEntropyLoss()
    model.train()
    for epoch in range(args.epochs):
        for batch in tqdm(loader, desc=f"fine-tune epoch {epoch + 1}"):
            opt.zero_grad()
            logits = model(batch["input_ids"].to(dev), batch["attention_mask"].to(dev))["detect_logits"]
            loss = loss_fn(logits, batch["is_error"].to(dev))
            loss.backward()
            opt.step()

    after = {"n5": eval_acc(model, n5_eval, dev), "n6": eval_acc(model, n6, dev), "n7": eval_acc(model, n7, dev)}
    args.out.mkdir(parents=True, exist_ok=True)
    torch.save({"model": model.state_dict(), "config": cfg.__dict__}, args.out / "best.pt")
    report = {
        "fine_tune_n5_examples": len(n5_train),
        "eval_n5_examples": len(n5_eval),
        "eval_n6_examples": len(n6),
        "eval_n7_examples": len(n7),
        "before": before,
        "after": after,
    }
    (args.out / "metrics.json").write_text(json.dumps(report, indent=2))
    plot_before_after(before, after, args.out / "finetune_n5_accuracy.png")
    print((args.out / "metrics.json").read_text())


if __name__ == "__main__":
    main()
