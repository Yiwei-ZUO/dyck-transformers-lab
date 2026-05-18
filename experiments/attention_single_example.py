from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", str(Path(".mplconfig").resolve()))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch

from dyck_transformers.config import DATA_DIR, ID_TO_TOKEN, RUNS_DIR, ModelConfig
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
    p.add_argument("--layer", type=int, default=1)
    p.add_argument("--head", type=int, default=1)
    p.add_argument("--index", type=int, default=0)
    p.add_argument("--out", type=Path, default=RUNS_DIR / "attention" / "single_example.png")
    args = p.parse_args()

    dev = device()
    ckpt = torch.load(args.checkpoint, map_location=dev)
    cfg = ModelConfig(**ckpt["config"])
    model = DyckTransformer(cfg).to(dev)
    model.load_state_dict(ckpt["model"])
    model.eval()

    examples = [ex for ex in load_examples(args.split) if ex.error_type == "none"]
    ex = examples[args.index]
    batch = DyckDataset([ex])[0]
    input_ids = batch["input_ids"].unsqueeze(0).to(dev)
    mask = batch["attention_mask"].unsqueeze(0).to(dev)

    with torch.no_grad():
        out = model(input_ids, mask, need_weights=True)
    valid_len = int(mask.sum().item())
    attn = out["attentions"][args.layer][0, args.head, :valid_len, :valid_len].cpu().numpy()
    tokens = [ID_TO_TOKEN[int(x)] for x in input_ids[0, :valid_len].cpu().tolist()]

    args.out.parent.mkdir(parents=True, exist_ok=True)
    plt.figure(figsize=(max(6, valid_len * 0.35), max(5, valid_len * 0.35)))
    vmax = float(attn.max())
    plt.imshow(attn, cmap="Blues", vmin=0, vmax=vmax)
    plt.colorbar(label="attention")
    plt.xticks(range(valid_len), tokens, rotation=90)
    plt.yticks(range(valid_len), tokens)
    plt.title(f"Single correct string attention, L{args.layer + 1}-H{args.head + 1}: {ex.input_text}")
    for i, j in matched_pairs(ex.input_text):
        ii, jj = i + 1, j + 1
        plt.scatter([jj, ii], [ii, jj], marker="x", c="red", s=60)
    plt.tight_layout()
    plt.savefig(args.out, dpi=220)
    plt.close()
    print(f"string={ex.input_text}")
    print(f"matched_pairs={matched_pairs(ex.input_text)}")
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
