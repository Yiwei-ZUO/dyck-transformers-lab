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
from torch.utils.data import DataLoader

from dyck_transformers.config import DATA_DIR, RUNS_DIR, ModelConfig
from dyck_transformers.data import DyckDataset, load_examples, matched_pairs
from dyck_transformers.model import DyckTransformer


def device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", type=Path, default=RUNS_DIR / "detect" / "best.pt")
    p.add_argument("--split", type=Path, default=DATA_DIR / "test.csv")
    p.add_argument("--n", type=int, default=100)
    p.add_argument("--out", type=Path, default=RUNS_DIR / "attention")
    args = p.parse_args()
    dev = device()
    ckpt = torch.load(args.checkpoint, map_location=dev)
    cfg = ModelConfig(**ckpt["config"])
    model = DyckTransformer(cfg).to(dev)
    model.load_state_dict(ckpt["model"])
    model.eval()

    correct = [ex for ex in load_examples(args.split) if ex.error_type == "none"][: args.n]
    loader = DataLoader(DyckDataset(correct), batch_size=16)
    sums = None
    counts = None
    count = 0
    max_valid_len = 0
    pair_scores: dict[str, dict[str, list[float]]] = {}

    with torch.no_grad():
        for batch in loader:
            out = model(batch["input_ids"].to(dev), batch["attention_mask"].to(dev), need_weights=True)
            attentions = [a.cpu().numpy() for a in out["attentions"]]
            if sums is None:
                sums = [np.zeros_like(a[0]) for a in attentions]
                counts = [np.zeros_like(a[0]) for a in attentions]
            for li, a in enumerate(attentions):
                for bi, text in enumerate(batch["text"]):
                    valid_len = int(batch["attention_mask"][bi].sum().item())
                    max_valid_len = max(max_valid_len, valid_len)
                    sums[li][:, :valid_len, :valid_len] += a[bi, :, :valid_len, :valid_len]
                    counts[li][:, :valid_len, :valid_len] += 1
                    for i, j in matched_pairs(text):
                        ii, jj = i + 1, j + 1
                        if jj < a.shape[-1]:
                            for h in range(a.shape[1]):
                                key = f"layer{li}_head{h}"
                                pair_scores.setdefault(key, {"opener_to_closer": [], "closer_to_opener": []})
                                pair_scores[key]["opener_to_closer"].append(float(a[bi, h, ii, jj]))
                                pair_scores[key]["closer_to_opener"].append(float(a[bi, h, jj, ii]))
            count += len(batch["text"])

    args.out.mkdir(parents=True, exist_ok=True)
    summary = {}
    for key, scores in sorted(pair_scores.items()):
        forward = scores["opener_to_closer"]
        backward = scores["closer_to_opener"]
        combined = forward + backward
        summary[key] = {
            "opener_to_closer_mean": float(np.mean(forward)),
            "opener_to_closer_std": float(np.std(forward)),
            "closer_to_opener_mean": float(np.mean(backward)),
            "closer_to_opener_std": float(np.std(backward)),
            "combined_mean": float(np.mean(combined)),
            "combined_std": float(np.std(combined)),
        }
    (args.out / "matching_scores.json").write_text(json.dumps(summary, indent=2))

    assert sums is not None
    assert counts is not None
    averages = [np.divide(mat, cnt, out=np.zeros_like(mat), where=cnt > 0)[:, :max_valid_len, :max_valid_len] for mat, cnt in zip(sums, counts)]
    vmax = max(float(avg.max()) for avg in averages)
    for li, avg in enumerate(averages):
        for h in range(avg.shape[0]):
            head_matrix = avg[h]
            head_vmax = float(np.percentile(head_matrix[head_matrix > 0], 98)) if np.any(head_matrix > 0) else 1.0
            plt.figure(figsize=(5, 4))
            plt.imshow(head_matrix, cmap="YlGnBu", vmin=0, vmax=head_vmax)
            plt.colorbar(label="attention")
            plt.title(f"Layer {li}, head {h}")
            plt.tight_layout()
            plt.savefig(args.out / f"layer{li}_head{h}.png", dpi=180)
            plt.close()

    n_layers = len(averages)
    n_heads = averages[0].shape[0]
    fig, axes = plt.subplots(n_layers, n_heads, figsize=(3.2 * n_heads, 3.0 * n_layers), squeeze=False)
    for li, avg in enumerate(averages):
        for h in range(n_heads):
            ax = axes[li][h]
            im = ax.imshow(avg[h], cmap="Blues", vmin=0, vmax=vmax)
            ax.set_title(f"L{li + 1}-H{h + 1}", fontsize=9)
            ax.set_xticks([])
            ax.set_yticks([])
    fig.suptitle(f"Mean attention per layer/head over {count} correct Dyck strings", fontsize=12)
    fig.colorbar(im, ax=axes.ravel().tolist(), shrink=0.6)
    fig.savefig(args.out / "attention_grid.png", dpi=220, bbox_inches="tight")
    plt.close(fig)

    fig, axes = plt.subplots(n_layers, n_heads, figsize=(3.2 * n_heads, 3.0 * n_layers), squeeze=False)
    for li, avg in enumerate(averages):
        for h in range(n_heads):
            ax = axes[li][h]
            head_matrix = avg[h]
            head_vmax = float(np.percentile(head_matrix[head_matrix > 0], 98)) if np.any(head_matrix > 0) else 1.0
            ax.imshow(head_matrix, cmap="YlGnBu", vmin=0, vmax=head_vmax)
            ax.set_title(f"L{li + 1}-H{h + 1}", fontsize=9)
            ax.set_xticks([])
            ax.set_yticks([])
    fig.suptitle(f"Mean attention per layer/head, per-head contrast over {count} correct Dyck strings", fontsize=12)
    fig.text(
        0.5,
        0.02,
        "Darker colour means higher attention. Each head uses its own colour scale.",
        ha="center",
        fontsize=10,
    )
    fig.savefig(args.out / "attention_grid_enhanced.png", dpi=220, bbox_inches="tight")
    plt.close(fig)

    opener_to_closer = np.zeros((n_layers, n_heads))
    closer_to_opener = np.zeros((n_layers, n_heads))
    for li in range(n_layers):
        for h in range(n_heads):
            item = summary[f"layer{li}_head{h}"]
            opener_to_closer[li, h] = item["opener_to_closer_mean"]
            closer_to_opener[li, h] = item["closer_to_opener_mean"]

    fig, axes = plt.subplots(1, 2, figsize=(9.5, 4), squeeze=False, constrained_layout=True)
    for ax, data, title in [
        (axes[0][0], opener_to_closer, r"Mean matched-pair attention: $i\to j$"),
        (axes[0][1], closer_to_opener, r"Mean matched-pair attention: $j\to i$"),
    ]:
        im = ax.imshow(data, cmap="YlOrRd", vmin=min(opener_to_closer.min(), closer_to_opener.min()), vmax=max(opener_to_closer.max(), closer_to_opener.max()))
        ax.set_title(title, fontsize=10)
        ax.set_xlabel("head")
        ax.set_ylabel("layer")
        ax.set_xticks(range(n_heads), [f"H{h + 1}" for h in range(n_heads)])
        ax.set_yticks(range(n_layers), [f"L{li + 1}" for li in range(n_layers)])
        for li in range(n_layers):
            for h in range(n_heads):
                ax.text(h, li, f"{data[li, h]:.3f}", ha="center", va="center", fontsize=8)
    fig.colorbar(im, ax=axes.ravel().tolist(), location="right", shrink=0.85, pad=0.03, label="mean attention")
    fig.savefig(args.out / "matched_pair_attention_heatmap.png", dpi=220, bbox_inches="tight")
    plt.close(fig)
    print((args.out / "matching_scores.json").read_text()[:2000])


if __name__ == "__main__":
    main()
