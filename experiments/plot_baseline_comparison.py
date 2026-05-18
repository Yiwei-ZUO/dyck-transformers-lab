from __future__ import annotations

import json
import os
import sys
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", str(Path(".mplconfig").resolve()))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from dyck_transformers.config import RUNS_DIR


def main() -> None:
    detect = json.loads((RUNS_DIR / "detect" / "metrics.json").read_text())
    ood = json.loads((RUNS_DIR / "ood" / "metrics.json").read_text())
    labels = ["In-dist. test", "OOD"]
    transformer = [detect["test_accuracy"], ood["overall"]]
    pda = [1.0, 1.0]

    out_dir = RUNS_DIR / "baseline_comparison"
    out_dir.mkdir(parents=True, exist_ok=True)

    x = range(len(labels))
    width = 0.35
    plt.figure(figsize=(7, 4.5))
    plt.bar([i - width / 2 for i in x], transformer, width=width, label="Transformer")
    plt.bar([i + width / 2 for i in x], pda, width=width, label="PDA baseline")
    for i, value in enumerate(transformer):
        plt.text(i - width / 2, value + 0.012, f"{value:.3f}", ha="center", fontsize=7)
    for i, value in enumerate(pda):
        plt.text(i + width / 2, value + 0.012, f"{value:.3f}", ha="center", fontsize=7)
    plt.axhline(0.5, linestyle="--", color="gray", linewidth=1, alpha=0.7, label="random baseline")
    plt.xticks(list(x), labels)
    plt.ylim(0, 1.08)
    plt.ylabel("accuracy")
    plt.title("Transformer vs PDA baseline")
    plt.legend(loc="center left", bbox_to_anchor=(1.02, 0.5), fontsize=8)
    plt.tight_layout()
    plt.savefig(out_dir / "transformer_vs_pda_indist_ood.png", dpi=180)
    plt.close()
    print(f"wrote {out_dir / 'transformer_vs_pda_indist_ood.png'}")


if __name__ == "__main__":
    main()
