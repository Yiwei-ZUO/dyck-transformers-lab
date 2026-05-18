from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
RUNS_DIR = ROOT / "runs"
PLOTS_DIR = ROOT / "plots"

PAD = "[PAD]"
CLS = "[CLS]"
SEP = "[SEP]"
TOKENS = ["(", ")", "[", "]", PAD, CLS, SEP]
TOKEN_TO_ID = {tok: i for i, tok in enumerate(TOKENS)}
ID_TO_TOKEN = {i: tok for tok, i in TOKEN_TO_ID.items()}

PAD_ID = TOKEN_TO_ID[PAD]
CLS_ID = TOKEN_TO_ID[CLS]
SEP_ID = TOKEN_TO_ID[SEP]

PAIRS = [("(", ")"), ("[", "]")]
OPEN_TO_CLOSE = dict(PAIRS)
CLOSE_TO_OPEN = {c: o for o, c in PAIRS}
OPENERS = set(OPEN_TO_CLOSE)
CLOSERS = set(CLOSE_TO_OPEN)

ERROR_TYPES = ["none", "E1", "E2", "E3", "E4"]
ERROR_TO_ID = {name: i for i, name in enumerate(ERROR_TYPES)}
ID_TO_ERROR = {i: name for name, i in ERROR_TO_ID.items()}

CORRECTION_LABELS = ["OK", "DELETE"]
for tok in ["(", ")", "[", "]"]:
    CORRECTION_LABELS.append(f"INSERT_{tok}")
for tok in ["(", ")", "[", "]"]:
    CORRECTION_LABELS.append(f"REPLACE_{tok}")
LABEL_TO_ID = {name: i for i, name in enumerate(CORRECTION_LABELS)}
ID_TO_LABEL = {i: name for name, i in LABEL_TO_ID.items()}
OK_ID = LABEL_TO_ID["OK"]


@dataclass(frozen=True)
class ModelConfig:
    max_len: int = 80
    vocab_size: int = len(TOKENS)
    d_model: int = 128
    n_heads: int = 4
    n_layers: int = 4
    dropout: float = 0.1
    ff_dim: int = 512
