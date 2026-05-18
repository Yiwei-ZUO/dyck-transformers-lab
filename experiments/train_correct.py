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

from dyck_transformers.baseline import is_dyck
from dyck_transformers.config import DATA_DIR, ID_TO_LABEL, RUNS_DIR, ModelConfig
from dyck_transformers.data import DyckDataset, load_examples
from dyck_transformers.model import DyckTransformer


def device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def corrected_candidates(text: str, pred_labels: list[int]) -> list[str]:
    """Apply predicted local edit labels and return plausible corrected strings.

    INSERT labels are locally ambiguous because the missing token has no input
    position. We evaluate both before-token and after-token insertion policies.
    """
    candidates = []
    for insert_after in [False, True]:
        out = []
        for ch, lab_id in zip(text, pred_labels):
            label = ID_TO_LABEL.get(int(lab_id), "OK")
            if label == "OK":
                out.append(ch)
            elif label == "DELETE":
                continue
            elif label.startswith("REPLACE_"):
                out.append(label.removeprefix("REPLACE_"))
            elif label.startswith("INSERT_"):
                tok = label.removeprefix("INSERT_")
                if insert_after:
                    out.append(ch)
                    out.append(tok)
                else:
                    out.append(tok)
                    out.append(ch)
            else:
                out.append(ch)
        candidates.append("".join(out))
    return candidates


def evaluate(model, loader, dev):
    model.eval()
    loss_fn = nn.CrossEntropyLoss(ignore_index=-100)
    total_loss, all_gold, all_pred, label_exact, repair_exact = 0.0, [], [], 0, 0
    with torch.no_grad():
        for batch in loader:
            ids = batch["input_ids"].to(dev)
            mask = batch["attention_mask"].to(dev)
            gold = batch["correction_labels"].to(dev)
            logits = model(ids, mask)["correct_logits"]
            total_loss += loss_fn(logits.transpose(1, 2), gold).item() * ids.size(0)
            pred = logits.argmax(-1)
            valid = gold != -100
            all_gold.extend(gold[valid].cpu().tolist())
            all_pred.extend(pred[valid].cpu().tolist())
            label_exact += ((pred == gold) | ~valid).all(dim=1).sum().item()
            for bi, text in enumerate(batch["text"]):
                n = min(len(text), pred.shape[1] - 2)
                token_pred = pred[bi, 1 : n + 1].cpu().tolist()
                repair_exact += int(any(is_dyck(candidate) for candidate in corrected_candidates(text, token_pred)))
    return {
        "loss": total_loss / len(loader.dataset),
        "token_accuracy": accuracy_score(all_gold, all_pred),
        "exact_match": repair_exact / len(loader.dataset),
        "label_exact_match": label_exact / len(loader.dataset),
    }


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--epochs", type=int, default=10)
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--d-model", type=int, default=128)
    p.add_argument("--layers", type=int, default=4)
    p.add_argument("--out", type=Path, default=RUNS_DIR / "correct")
    args = p.parse_args()

    dev = device()
    cfg = ModelConfig(d_model=args.d_model, ff_dim=4 * args.d_model, n_layers=args.layers)
    model = DyckTransformer(cfg).to(dev)
    train_loader = DataLoader(DyckDataset(load_examples(DATA_DIR / "train.csv")), batch_size=args.batch_size, shuffle=True)
    dev_loader = DataLoader(DyckDataset(load_examples(DATA_DIR / "dev.csv")), batch_size=args.batch_size)
    test_loader = DataLoader(DyckDataset(load_examples(DATA_DIR / "test.csv")), batch_size=args.batch_size)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-2)
    loss_fn = nn.CrossEntropyLoss(ignore_index=-100)
    args.out.mkdir(parents=True, exist_ok=True)
    best = -1.0
    history = []

    for epoch in range(args.epochs):
        model.train()
        for batch in tqdm(train_loader, desc=f"correct epoch {epoch + 1}"):
            ids = batch["input_ids"].to(dev)
            mask = batch["attention_mask"].to(dev)
            gold = batch["correction_labels"].to(dev)
            opt.zero_grad()
            logits = model(ids, mask)["correct_logits"]
            loss = loss_fn(logits.transpose(1, 2), gold)
            loss.backward()
            opt.step()
        metrics = evaluate(model, dev_loader, dev)
        history.append(metrics)
        print(f"epoch={epoch + 1} dev_token_acc={metrics['token_accuracy']:.4f} dev_exact={metrics['exact_match']:.4f}")
        if metrics["exact_match"] > best:
            best = metrics["exact_match"]
            torch.save({"model": model.state_dict(), "config": cfg.__dict__}, args.out / "best.pt")

    ckpt = torch.load(args.out / "best.pt", map_location=dev)
    model.load_state_dict(ckpt["model"])
    test = evaluate(model, test_loader, dev)
    report = {"test": test, "history": history}
    (args.out / "metrics.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
