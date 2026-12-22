"""Project-specific settings for HealthRAG. The notebooks and the app only
talk to the data through this module, so the same notebooks also serve the
ML Study Assistant (which has its own project.py)."""
from __future__ import annotations

from pathlib import Path

import pandas as pd

from .chunk import chunk_frame

NAME = "HealthRAG"
ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
MODELS = ROOT / "models"
RESULTS = ROOT / "results"
IMAGES = ROOT / "images"

KEY_COL = "answer_key"          # a chunk is "correct" for a question if this key matches
STYLE_COL = "style"             # original / paraphrase / unanswerable
UNANSWERABLE = "unanswerable"
CHUNK_SIZES = [200, 300, 500]
OVERLAP = 50

DOMAIN_RULES = (
    "5. This is general health education. Never diagnose the user, never recommend a medicine dose, "
    "and do not tell the user what they personally have."
)


def eval_path() -> Path:
    """The reviewed evaluation set if it exists, otherwise the draft."""
    reviewed = ROOT / "eval" / "eval_set.csv"
    return reviewed if reviewed.exists() else ROOT / "eval" / "eval_set_draft.csv"


def load_eval() -> pd.DataFrame:
    df = pd.read_csv(eval_path()).fillna({"answer_key": ""})
    df["is_unanswerable"] = df[STYLE_COL] == UNANSWERABLE
    # MedQuAD sometimes answers the same question on two pages; either answer counts as correct
    kb = load_kb()
    same_q = kb.groupby(kb.question.str.lower().str.strip())[KEY_COL].agg(set)
    df["gold"] = [{key} | same_q.get(str(q).lower().strip(), set()) if key else set()
                  for key, q in zip(df[KEY_COL], df["medquad_question"])]
    return df


def load_kb() -> pd.DataFrame:
    return pd.read_parquet(DATA / "kb_pairs.parquet")


def make_chunks(size: int = 300, overlap: int = OVERLAP) -> pd.DataFrame:
    return chunk_frame(load_kb(), "answer", size=size, overlap=overlap, prefix_col="focus",
                       keep_cols=["qid", "doc_id", "answer_key", "collection", "source", "url", "focus",
                                  "qtype"])


def cite_label(chunk) -> str:
    return f"{chunk['source']}: {chunk['focus']}"


def cite_link(chunk) -> str:
    return chunk["url"]
