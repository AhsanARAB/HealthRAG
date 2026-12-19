"""Load MedQuAD XML files into a pandas DataFrame (one row per question-answer pair)."""
from __future__ import annotations

import hashlib
from pathlib import Path
import xml.etree.ElementTree as ET

import pandas as pd

from .clean import clean_text, normalise_for_dedup

# The nine collections whose answers were kept by the dataset authors.
# (10_MPlus_ADAM_QA, 11_MPlusDrugs_QA and 12_MPlusHerbsSupplements_QA have
# their answers removed for MedlinePlus copyright reasons.)
COLLECTIONS = [
    "1_CancerGov_QA", "2_GARD_QA", "3_GHR_QA", "4_MPlus_Health_Topics_QA", "5_NIDDK_QA",
    "6_NINDS_QA", "7_SeniorHealth_QA", "8_NHLBI_QA_XML", "9_CDC_QA",
]


def _text(el):
    return el.text.strip() if el is not None and el.text else ""


def parse_file(path: Path, collection: str) -> list[dict]:
    root = ET.parse(path).getroot()
    focus = _text(root.find("Focus"))
    cuis = [c.text for c in root.iter("CUI") if c.text]
    stypes = [s.text for s in root.iter("SemanticType") if s.text]
    synonyms = [s.text for s in root.iter("Synonym") if s.text]
    rows = []
    for pair in root.iter("QAPair"):
        q = pair.find("Question")
        a = pair.find("Answer")
        rows.append({
            "collection": collection,
            "source": root.get("source", ""),
            "url": root.get("url", ""),
            "doc_id": f"{collection}/{root.get('id')}",
            "qid": f"{collection}/{q.get('qid') if q is not None else ''}",
            "qtype": q.get("qtype", "") if q is not None else "",
            "question": _text(q),
            "answer_raw": a.text if a is not None and a.text else "",
            "focus": focus,
            "cui": ";".join(cuis),
            "semantic_type": ";".join(stypes),
            "synonyms": ";".join(synonyms),
        })
    return rows


def load_medquad(root: str | Path, collections=COLLECTIONS) -> pd.DataFrame:
    root = Path(root)
    rows = []
    for coll in collections:
        for f in sorted((root / coll).glob("*.xml")):
            rows.extend(parse_file(f, coll))
    df = pd.DataFrame(rows)
    df["question"] = df["question"].str.replace(r"\s+\?", "?", regex=True).str.replace(r"\?+", "?", regex=True)
    df["answer"] = df["answer_raw"].map(clean_text)
    df["answer_words"] = df["answer"].str.split().str.len().fillna(0).astype(int)
    norm = df["answer"].map(normalise_for_dedup)
    df["answer_key"] = norm.map(lambda s: hashlib.md5(s.encode()).hexdigest()[:12])
    return df
