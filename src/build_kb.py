"""Build the HealthRAG knowledge base and the evaluation-question pools.

Usage:  python -m src.build_kb --medquad path/to/MedQuAD --out data

Outputs (in --out):
  medquad_all.parquet      every QA pair of the nine collections, cleaned
  kb_pairs.parquet         the ~5,000 QA pairs in the knowledge base
  heldout_pairs.parquet    QA pairs of 50 topics deliberately left out (for unanswerable questions)
  chunks_300.parquet       chunked knowledge base (300 words, 50 overlap)
  eval_pool.csv            candidate questions for the 350-question evaluation set
"""
from __future__ import annotations

import argparse
import re
from pathlib import Path

import numpy as np
import pandas as pd

from .chunk import chunk_frame
from .medquad import load_medquad

SEED = 42
TARGET_PAIRS = 5000
MIN_PER_SOURCE = 250
N_HELDOUT_TOPICS = 50


def sample_kb(df: pd.DataFrame, rng) -> pd.DataFrame:
    """Sample whole topics (focus documents) per collection until each quota is met."""
    sizes = df.groupby("collection").size()
    quotas = {c: int(min(n, max(MIN_PER_SOURCE, round(TARGET_PAIRS * n / len(df))))) for c, n in sizes.items()}
    picked = []
    for coll, quota in quotas.items():
        part = df[df.collection == coll]
        docs = part.doc_id.unique()
        rng.shuffle(docs)
        total = 0
        for d in docs:
            if total >= quota:
                break
            rows = part[part.doc_id == d]
            picked.append(rows)
            total += len(rows)
    return pd.concat(picked)


def pick_heldout(df: pd.DataFrame, kb: pd.DataFrame, rng) -> pd.DataFrame:
    """Topics that are not in the knowledge base and whose name never appears in it."""
    kb_text = " ".join(kb.answer.str.lower()) + " " + " ".join(kb.focus.str.lower())
    rest = df[~df.doc_id.isin(kb.doc_id)]
    focuses = rest.groupby(["collection", "focus"]).size().reset_index(name="n")
    focuses = focuses[focuses.focus.str.len() > 3]
    ok = []
    for _, r in focuses.sample(frac=1, random_state=SEED).iterrows():
        name = r.focus.lower()
        if re.search(r"\b" + re.escape(name) + r"\b", kb_text):
            continue
        ok.append(r)
    ok = pd.DataFrame(ok)
    # Spread the 50 topics over the collections, roughly in proportion.
    per = (ok.groupby("collection").size() / len(ok) * N_HELDOUT_TOPICS).round().clip(lower=2).astype(int)
    chosen = []
    for coll, n in per.items():
        chosen.append(ok[ok.collection == coll].head(n))
    chosen = pd.concat(chosen).head(N_HELDOUT_TOPICS)
    return rest.merge(chosen[["collection", "focus"]], on=["collection", "focus"])


def build_eval_pool(kb: pd.DataFrame, heldout: pd.DataFrame, rng) -> pd.DataFrame:
    """150 original-wording + 150 to-paraphrase questions from the KB, 50 unanswerable topics."""
    kb = kb[(kb.answer_words >= 15) & (kb.question.str.len() > 0)]
    kb = kb.drop_duplicates("answer_key")
    # Stratify by collection so that every source is represented.
    weights = kb.groupby("collection").collection.transform("count") ** 0.5
    weights = (1 / weights) / (1 / weights).sum()
    sample = kb.sample(n=300, weights=weights, random_state=SEED)
    orig, para = sample.iloc[:150].copy(), sample.iloc[150:].copy()
    orig["style"], para["style"] = "original", "paraphrase"
    un = heldout.drop_duplicates("focus").copy()
    un = un.sample(n=min(50, len(un)), random_state=SEED)
    un["style"] = "unanswerable"
    pool = pd.concat([orig, para, un])
    pool["eval_question"] = np.where(pool["style"] == "original", pool["question"], "")
    cols = ["style", "eval_question", "question", "qtype", "focus", "collection", "url", "qid",
            "answer_key", "answer"]
    pool = pool[cols].rename(columns={"question": "medquad_question", "answer": "reference_answer"})
    pool.loc[pool["style"] == "unanswerable", ["answer_key"]] = ""
    pool.insert(0, "eval_id", [f"Q{i:03d}" for i in range(1, len(pool) + 1)])
    return pool


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--medquad", required=True)
    ap.add_argument("--out", default="data")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(SEED)

    df = load_medquad(args.medquad)
    n0 = len(df)
    df = df[df.answer_words > 0]
    n_empty = n0 - len(df)
    df.to_parquet(out / "medquad_all.parquet", index=False)

    kb = sample_kb(df, rng)
    heldout = pick_heldout(df, kb, rng)
    n_kb_raw = len(kb)
    kb = kb.drop_duplicates("answer_key")           # exact duplicate answers
    kb.to_parquet(out / "kb_pairs.parquet", index=False)
    heldout.to_parquet(out / "heldout_pairs.parquet", index=False)

    chunks = chunk_frame(kb, "answer", size=300, overlap=50, prefix_col="focus",
                         keep_cols=["qid", "doc_id", "answer_key", "collection", "source", "url", "focus",
                                    "qtype"])
    chunks.to_parquet(out / "chunks_300.parquet", index=False)

    pool = build_eval_pool(kb, heldout, rng)
    pool.to_csv(out / "eval_pool.csv", index=False)

    print(f"QA pairs in 9 collections: {n0}  (empty answers dropped: {n_empty})")
    print(f"KB pairs sampled: {n_kb_raw}, after removing duplicate answers: {len(kb)}")
    print(f"KB topics: {kb.doc_id.nunique()}  chunks: {len(chunks)}")
    print(f"Held-out topics: {heldout.focus.nunique()}  pairs: {len(heldout)}")
    print(pool["style"].value_counts().to_string())


if __name__ == "__main__":
    main()
