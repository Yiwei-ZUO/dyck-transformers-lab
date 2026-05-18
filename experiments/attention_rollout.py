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


def attention_rollout(attentions: list[torch.Tensor], valid_len: int) -> torch.Tensor:
    rollout = torch.eye(valid_len)
    for layer_attn in attentions:
        # layer_attn: heads x seq x seq for one example.
        a = layer_attn[:, :valid_len, :valid_len].mean(dim=0)
        a = a + torch.eye(valid_len)
        a = a / a.sum(dim=-1, keepdim=True)
        rollout = a @ rollout
    return rollout[0]


def mean(xs: list[float]) -> float:
    return sum(xs) / len(xs) if xs else 0.0


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", type=Path, default=RUNS_DIR / "detect" / "best.pt")
    p.add_argument("--split", type=Path, default=DATA_DIR / "test.csv")
    p.add_argument("--n", type=int, default=500)
    p.add_argument("--window", type=int, default=1)
    p.add_argument("--out", type=Path, default=RUNS_DIR / "attention_rollout")
    args = p.parse_args()

    dev = device()
    model = load_model(args.checkpoint, dev)
    examples = [ex for ex in load_examples(args.split) if ex.error_type != "none"][: args.n]
    loader = DataLoader(DyckDataset(examples), batch_size=8)

    error_weights: list[float] = []
    non_error_weights: list[float] = []
    ratios: list[float] = []
    cursor = 0

    with torch.no_grad():
        for batch in loader:
            out = model(batch["input_ids"].to(dev), batch["attention_mask"].to(dev), need_weights=True)
            attentions = [a.cpu() for a in out["attentions"]]
            for bi, text in enumerate(batch["text"]):
                ex = examples[cursor + bi]
                valid_len = min(len(text) + 2, attentions[0].shape[-1])
                one_example_attn = [a[bi] for a in attentions]
                cls_rollout = attention_rollout(one_example_attn, valid_len)

                # +1 because token position 0 is [CLS].
                err_pos = min(max(ex.error_pos + 1, 1), valid_len - 2)
                err_positions = set(range(max(1, err_pos - args.window), min(valid_len - 1, err_pos + args.window + 1)))
                err_vals = [float(cls_rollout[i]) for i in err_positions]
                other_vals = [float(cls_rollout[i]) for i in range(1, valid_len - 1) if i not in err_positions]

                err_mean = mean(err_vals)
                other_mean = mean(other_vals)
                error_weights.append(err_mean)
                non_error_weights.append(other_mean)
                if other_mean > 0:
                    ratios.append(err_mean / other_mean)
            cursor += len(batch["text"])

    report = {
        "n_erroneous": len(examples),
        "error_window": args.window,
        "mean_error_rollout_weight": mean(error_weights),
        "mean_non_error_rollout_weight": mean(non_error_weights),
        "mean_error_to_non_error_ratio": mean(ratios),
    }
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "metrics.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
