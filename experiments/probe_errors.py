from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import torch
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error
from torch.utils.data import DataLoader

from dyck_transformers.config import DATA_DIR, RUNS_DIR, ModelConfig
from dyck_transformers.data import DyckDataset, load_examples, prefix_depths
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


def collect_token_representations(model, examples, dev, layer: int):
    loader = DataLoader(DyckDataset(examples), batch_size=128)
    xs, ys = [], []
    model.eval()
    with torch.no_grad():
        for batch in loader:
            out = model(batch["input_ids"].to(dev), batch["attention_mask"].to(dev))
            h = out["hidden_states"][layer].cpu().numpy()
            for bi, text in enumerate(batch["text"]):
                n = min(len(text), h.shape[1] - 2)
                xs.append(h[bi, 1 : n + 1, :])
                ys.append(np.array(prefix_depths(text[:n]), dtype=np.float32))
    return np.concatenate(xs, axis=0), np.concatenate(ys, axis=0)


def plot_probe_error_summary(report: dict, out_path: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(8, 3.6))

    axes[0].bar(
        ["before error", "after error"],
        [report["before_error_mae"], report["after_error_mae"]],
        color=["#377eb8", "#4daf4a"],
    )
    axes[0].set_ylabel("mean absolute error")
    axes[0].set_title("Depth probe error")

    axes[1].bar(
        ["mean distance", "within +/-2"],
        [report["localisation_mean_distance"], report["localisation_within_2_tokens"]],
        color=["#984ea3", "#ff7f00"],
    )
    axes[1].set_title("Error localisation")
    axes[1].set_ylabel("value")

    fig.suptitle("Local depth probe on erroneous strings", fontsize=12)
    fig.tight_layout()
    fig.savefig(out_path, dpi=200)
    plt.close(fig)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", type=Path, default=RUNS_DIR / "detect" / "best.pt")
    p.add_argument("--split", type=Path, default=DATA_DIR / "test.csv")
    p.add_argument("--layer", type=int, default=3)
    p.add_argument("--train-correct", type=int, default=1000)
    p.add_argument("--eval-errors", type=int, default=1000)
    p.add_argument("--out", type=Path, default=RUNS_DIR / "probe_errors")
    args = p.parse_args()

    dev = device()
    model = load_model(args.checkpoint, dev)
    examples = load_examples(args.split)
    correct = [ex for ex in examples if ex.error_type == "none"][: args.train_correct]
    errors = [ex for ex in examples if ex.error_type != "none"][: args.eval_errors]

    x_train, y_train = collect_token_representations(model, correct, dev, args.layer)
    probe = LinearRegression().fit(x_train, y_train)

    before_abs, after_abs = [], []
    localisation_hits_2 = 0
    localisation_distances = []
    loader = DataLoader(DyckDataset(errors), batch_size=64)
    cursor = 0
    with torch.no_grad():
        for batch in loader:
            out = model(batch["input_ids"].to(dev), batch["attention_mask"].to(dev))
            h = out["hidden_states"][args.layer].cpu().numpy()
            for bi, text in enumerate(batch["text"]):
                ex = errors[cursor + bi]
                n = min(len(text), h.shape[1] - 2)
                pred = probe.predict(h[bi, 1 : n + 1, :])
                gold = np.array(prefix_depths(text[:n]), dtype=np.float32)
                abs_err = np.abs(pred - gold)
                err_pos = min(max(ex.error_pos, 0), n - 1)

                before_abs.extend(abs_err[: err_pos + 1].tolist())
                if err_pos + 1 < n:
                    after_abs.extend(abs_err[err_pos + 1 :].tolist())

                pred_error_pos = int(np.argmax(abs_err))
                distance = abs(pred_error_pos - err_pos)
                localisation_distances.append(distance)
                if distance <= 2:
                    localisation_hits_2 += 1
            cursor += len(batch["text"])

    report = {
        "layer": f"L{args.layer + 1}",
        "trained_on_correct_strings": len(correct),
        "evaluated_on_erroneous_strings": len(errors),
        "before_error_mae": float(np.mean(before_abs)),
        "after_error_mae": float(np.mean(after_abs)),
        "localisation_mean_distance": float(np.mean(localisation_distances)),
        "localisation_within_2_tokens": localisation_hits_2 / len(errors),
    }
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "metrics.json").write_text(json.dumps(report, indent=2))
    plot_probe_error_summary(report, args.out / "probe_errors_summary.png")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
