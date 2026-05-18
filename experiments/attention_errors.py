from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", str(Path(".mplconfig").resolve()))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch
import matplotlib.pyplot as plt
from torch.utils.data import DataLoader

from dyck_transformers.config import DATA_DIR, RUNS_DIR, ModelConfig
from dyck_transformers.data import DyckDataset, load_examples, matched_pairs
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


def mean(values: list[float]) -> float:
    return sum(values) / len(values) if values else 0.0


def plot_attention_error_summary(report: dict, out_path: Path) -> None:
    plt.figure(figsize=(4.8, 3.6))
    plt.bar(
        ["correct", "erroneous"],
        [report["correct_matched_pair_mean"], report["erroneous_matched_pair_mean"]],
        color=["#377eb8", "#e41a1c"],
    )
    plt.ylim(0, 0.08)
    plt.ylabel("mean matched-pair attention")
    plt.title("Matched-pair attention in L4-H2")
    plt.tight_layout()
    plt.savefig(out_path, dpi=200)
    plt.close()


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", type=Path, default=RUNS_DIR / "detect" / "best.pt")
    p.add_argument("--split", type=Path, default=DATA_DIR / "test.csv")
    p.add_argument("--n", type=int, default=100)
    p.add_argument("--layer", type=int, default=3)
    p.add_argument("--head", type=int, default=1)
    p.add_argument("--out", type=Path, default=RUNS_DIR / "attention_errors")
    args = p.parse_args()

    dev = device()
    model = load_model(args.checkpoint, dev)
    all_examples = load_examples(args.split)
    correct = [ex for ex in all_examples if ex.error_type == "none"][: args.n]
    erroneous = [ex for ex in all_examples if ex.error_type != "none"][: args.n]

    def collect(examples):
        loader = DataLoader(DyckDataset(examples), batch_size=16)
        pair_scores = []
        error_to_context = []
        cursor = 0
        with torch.no_grad():
            for batch in loader:
                out = model(batch["input_ids"].to(dev), batch["attention_mask"].to(dev), need_weights=True)
                attn = out["attentions"][args.layer][:, args.head].cpu()
                for bi, text in enumerate(batch["text"]):
                    ex = examples[cursor + bi]
                    n = min(len(text) + 2, attn.shape[-1])
                    matrix = attn[bi, :n, :n]
                    for i, j in matched_pairs(text):
                        ii, jj = i + 1, j + 1
                        if jj < n:
                            pair_scores.extend([float(matrix[ii, jj]), float(matrix[jj, ii])])
                    if ex.error_pos >= 0:
                        pos = min(ex.error_pos + 1, n - 1)
                        lo = max(0, pos - 2)
                        hi = min(n, pos + 3)
                        local = float(matrix[pos, lo:hi].mean())
                        global_avg = float(matrix[pos].mean())
                        error_to_context.append(local - global_avg)
                cursor += len(batch["text"])
        return pair_scores, error_to_context

    correct_pairs, _ = collect(correct)
    error_pairs, error_context = collect(erroneous)

    report = {
        "head": f"layer{args.layer}_head{args.head}",
        "n_correct": len(correct),
        "n_erroneous": len(erroneous),
        "correct_matched_pair_mean": mean(correct_pairs),
        "erroneous_matched_pair_mean": mean(error_pairs),
        "error_position_local_attention_minus_row_mean": mean(error_context),
    }
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "metrics.json").write_text(json.dumps(report, indent=2))
    plot_attention_error_summary(report, args.out / "attention_errors_summary.png")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
