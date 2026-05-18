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
import numpy as np
import torch
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.metrics import accuracy_score, r2_score
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader

from dyck_transformers.config import DATA_DIR, RUNS_DIR, ModelConfig
from dyck_transformers.data import DyckDataset, load_examples, prefix_depths
from dyck_transformers.model import DyckTransformer


def device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def collect(model, examples, dev, batch_size=128):
    loader = DataLoader(DyckDataset(examples), batch_size=batch_size)
    cls_by_layer = []
    tok_by_layer = []
    global_depth = []
    local_depth = []
    model.eval()
    with torch.no_grad():
        for batch in loader:
            out = model(batch["input_ids"].to(dev), batch["attention_mask"].to(dev))
            layers = [h.cpu().numpy() for h in out["hidden_states"]]
            if not cls_by_layer:
                cls_by_layer = [[] for _ in layers]
                tok_by_layer = [[] for _ in layers]
            for li, h in enumerate(layers):
                cls_by_layer[li].append(h[:, 0, :])
                for bi, text in enumerate(batch["text"]):
                    n = min(len(text), h.shape[1] - 2)
                    tok_by_layer[li].append(h[bi, 1 : n + 1, :])
            global_depth.extend(batch["max_depth"].numpy().tolist())
            for text in batch["text"]:
                local_depth.append(np.array(prefix_depths(text[:78]), dtype=np.float32))
    cls_by_layer = [np.concatenate(xs, axis=0) for xs in cls_by_layer]
    tok_by_layer = [np.concatenate(xs, axis=0) for xs in tok_by_layer]
    local_y = np.concatenate(local_depth, axis=0)
    return cls_by_layer, tok_by_layer, np.array(global_depth), local_y


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", type=Path, default=RUNS_DIR / "detect" / "best.pt")
    p.add_argument("--max-examples", type=int, default=7000)
    p.add_argument("--test-size", type=float, default=0.3)
    p.add_argument("--seed", type=int, default=13)
    p.add_argument("--out", type=Path, default=RUNS_DIR / "probes")
    args = p.parse_args()
    dev = device()
    ckpt = torch.load(args.checkpoint, map_location=dev)
    cfg = ModelConfig(**ckpt["config"])
    model = DyckTransformer(cfg).to(dev)
    model.load_state_dict(ckpt["model"])

    examples = load_examples(DATA_DIR / "test.csv") + load_examples(DATA_DIR / "ood.csv")
    # Keep the probe balanced across depths 1..7 and focus on correct strings for
    # the main global/local depth probes.
    correct = [ex for ex in examples if ex.error_type == "none"]
    by_depth = {d: [ex for ex in correct if ex.max_depth == d] for d in range(1, 8)}
    per_depth = min(args.max_examples // 7, *(len(v) for v in by_depth.values()))
    balanced = []
    rng = np.random.default_rng(args.seed)
    for d in range(1, 8):
        idx = rng.choice(len(by_depth[d]), size=per_depth, replace=False)
        balanced.extend([by_depth[d][i] for i in idx])
    labels = [ex.max_depth for ex in balanced]
    train, test = train_test_split(
        balanced,
        test_size=args.test_size,
        random_state=args.seed,
        stratify=labels,
    )
    train_cls, train_tok, train_depth, train_local = collect(model, train, dev)
    test_cls, test_tok, test_depth, test_local = collect(model, test, dev)

    results = {"global": {}, "local": {}}
    for li, (xtr, xte) in enumerate(zip(train_cls, test_cls)):
        reg = LinearRegression().fit(xtr, train_depth)
        pred = reg.predict(xte)
        clf = LogisticRegression(max_iter=1000).fit(xtr, train_depth.astype(int))
        cpred = clf.predict(xte)
        results["global"][f"layer{li}"] = {
            "r2": float(r2_score(test_depth, pred)),
            "depth_accuracy": float(accuracy_score(test_depth.astype(int), cpred)),
        }

    for li, (xtr, xte) in enumerate(zip(train_tok, test_tok)):
        n = min(len(xtr), len(train_local))
        m = min(len(xte), len(test_local))
        reg = LinearRegression().fit(xtr[:n], train_local[:n])
        pred = reg.predict(xte[:m])
        clf = LogisticRegression(max_iter=1000).fit(xtr[:n], train_local[:n].astype(int))
        cpred = clf.predict(xte[:m])
        results["local"][f"layer{li}"] = {
            "r2": float(r2_score(test_local[:m], pred)),
            "depth_accuracy": float(accuracy_score(test_local[:m].astype(int), cpred)),
        }

    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "metrics.json").write_text(json.dumps(results, indent=2))

    layers = list(range(1, len(results["local"]) + 1))
    local_r2 = [results["local"][f"layer{i - 1}"]["r2"] for i in layers]
    local_acc = [results["local"][f"layer{i - 1}"]["depth_accuracy"] for i in layers]
    global_r2 = [results["global"][f"layer{i - 1}"]["r2"] for i in layers]
    global_acc = [results["global"][f"layer{i - 1}"]["depth_accuracy"] for i in layers]

    plt.figure()
    plt.plot(layers, local_r2, marker="o")
    for x, y in zip(layers, local_r2):
        plt.text(x, y + 0.03, f"{y:.3f}", ha="center", fontsize=9)
    plt.xticks(layers)
    plt.xlabel("layer")
    plt.ylabel(r"local depth probe $R^2$")
    plt.ylim(0, 1)
    plt.tight_layout()
    plt.savefig(args.out / "local_depth_r2_by_layer.png", dpi=180)
    plt.close()

    plt.figure()
    plt.plot(layers, local_acc, marker="o")
    plt.xticks(layers)
    plt.xlabel("layer")
    plt.ylabel("local depth accuracy")
    plt.tight_layout()
    plt.savefig(args.out / "local_depth_accuracy_by_layer.png", dpi=180)
    plt.close()

    plt.figure()
    plt.plot(layers, global_r2, marker="o", label=r"global depth $R^2$")
    plt.plot(layers, global_acc, marker="o", label="global depth accuracy")
    plt.xticks(layers)
    plt.xlabel("layer")
    plt.legend()
    plt.tight_layout()
    plt.savefig(args.out / "global_depth_probes_by_layer.png", dpi=180)
    plt.close()
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
