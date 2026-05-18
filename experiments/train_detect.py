from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", str(Path(".mplconfig").resolve()))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from torch import nn
from torch.utils.data import DataLoader
from tqdm import tqdm

from dyck_transformers.config import DATA_DIR, ERROR_TYPES, RUNS_DIR, ModelConfig
from dyck_transformers.data import DyckDataset, load_examples
from dyck_transformers.model import DyckTransformer


def device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def evaluate(model, loader, dev):
    model.eval()
    loss_fn = nn.CrossEntropyLoss()
    total_loss, y_true, y_pred, err_types = 0.0, [], [], []
    with torch.no_grad():
        for batch in loader:
            ids = batch["input_ids"].to(dev)
            mask = batch["attention_mask"].to(dev)
            gold = batch["is_error"].to(dev)
            logits = model(ids, mask)["detect_logits"]
            total_loss += loss_fn(logits, gold).item() * len(gold)
            pred = logits.argmax(-1).cpu().tolist()
            y_pred.extend(pred)
            y_true.extend(gold.cpu().tolist())
            err_types.extend(batch["error_type"])
    return {
        "loss": total_loss / len(loader.dataset),
        "accuracy": accuracy_score(y_true, y_pred),
        "macro_f1": f1_score(y_true, y_pred, average="macro"),
        "y_true": y_true,
        "y_pred": y_pred,
        "error_types": err_types,
    }


def plot_history(history, out_dir: Path):
    out_dir.mkdir(parents=True, exist_ok=True)
    for metric in ["loss", "accuracy"]:
        epochs = range(1, len(history[f"train_{metric}"]) + 1)
        plt.figure()
        plt.plot(epochs, history[f"train_{metric}"], marker="o", label=f"train {metric}")
        plt.plot(epochs, history[f"dev_{metric}"], marker="o", label=f"dev {metric}")
        plt.xlabel("epoch")
        plt.xticks(list(epochs))
        plt.legend()
        plt.tight_layout()
        plt.savefig(out_dir / f"detect_{metric}.png", dpi=180)
        plt.close()


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--epochs", type=int, default=10)
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--weight-decay", type=float, default=1e-2)
    p.add_argument("--d-model", type=int, default=128)
    p.add_argument("--layers", type=int, default=4)
    p.add_argument("--out", type=Path, default=RUNS_DIR / "detect")
    args = p.parse_args()

    dev = device()
    cfg = ModelConfig(d_model=args.d_model, ff_dim=4 * args.d_model, n_layers=args.layers)
    model = DyckTransformer(cfg).to(dev)
    train_loader = DataLoader(DyckDataset(load_examples(DATA_DIR / "train.csv")), batch_size=args.batch_size, shuffle=True)
    dev_loader = DataLoader(DyckDataset(load_examples(DATA_DIR / "dev.csv")), batch_size=args.batch_size)
    test_loader = DataLoader(DyckDataset(load_examples(DATA_DIR / "test.csv")), batch_size=args.batch_size)

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    loss_fn = nn.CrossEntropyLoss()
    history = {"train_loss": [], "train_accuracy": [], "dev_loss": [], "dev_accuracy": []}
    best_f1 = -1.0
    args.out.mkdir(parents=True, exist_ok=True)

    for epoch in range(args.epochs):
        model.train()
        total_loss, y_true, y_pred = 0.0, [], []
        for batch in tqdm(train_loader, desc=f"detect epoch {epoch + 1}"):
            ids = batch["input_ids"].to(dev)
            mask = batch["attention_mask"].to(dev)
            gold = batch["is_error"].to(dev)
            opt.zero_grad()
            logits = model(ids, mask)["detect_logits"]
            loss = loss_fn(logits, gold)
            loss.backward()
            opt.step()
            total_loss += loss.item() * len(gold)
            y_true.extend(gold.cpu().tolist())
            y_pred.extend(logits.argmax(-1).detach().cpu().tolist())
        train_acc = accuracy_score(y_true, y_pred)
        metrics = evaluate(model, dev_loader, dev)
        history["train_loss"].append(total_loss / len(train_loader.dataset))
        history["train_accuracy"].append(train_acc)
        history["dev_loss"].append(metrics["loss"])
        history["dev_accuracy"].append(metrics["accuracy"])
        print(f"epoch={epoch + 1} train_acc={train_acc:.4f} dev_acc={metrics['accuracy']:.4f} dev_f1={metrics['macro_f1']:.4f}")
        if metrics["macro_f1"] > best_f1:
            best_f1 = metrics["macro_f1"]
            torch.save({"model": model.state_dict(), "config": cfg.__dict__}, args.out / "best.pt")

    plot_history(history, args.out)
    ckpt = torch.load(args.out / "best.pt", map_location=dev)
    model.load_state_dict(ckpt["model"])
    test = evaluate(model, test_loader, dev)
    cm_error = confusion_matrix(test["y_true"], test["y_pred"]).tolist()
    per_type = {}
    for et_id, et_name in enumerate(ERROR_TYPES):
        idx = [i for i, x in enumerate(test["error_types"]) if int(x) == et_id]
        if idx:
            per_type[et_name] = accuracy_score([test["y_true"][i] for i in idx], [test["y_pred"][i] for i in idx])
    report = {
        "test_accuracy": test["accuracy"],
        "test_macro_f1": test["macro_f1"],
        "confusion_matrix_binary": cm_error,
        "accuracy_by_error_type": per_type,
        "classification_report": classification_report(test["y_true"], test["y_pred"], output_dict=True, zero_division=0),
        "history": history,
    }
    (args.out / "metrics.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2)[:2000])


if __name__ == "__main__":
    main()
