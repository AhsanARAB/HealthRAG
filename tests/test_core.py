"""Checks of cleaning, chunking, metrics and the evaluation set."""
import pandas as pd

from src import project as P
from src.chunk import split_words
from src.clean import clean_text
from src.evaluate import not_found_metrics, retrieval_metrics


def test_clean_text_removes_markup():
    assert clean_text("<p>High&nbsp;blood   pressure</p>") == "High blood pressure"


def test_chunks_overlap_and_cover_everything():
    words = [str(i) for i in range(700)]
    parts = [c.split() for c in split_words(" ".join(words), 300, 50)]
    assert all(len(p) <= 300 for p in parts)
    assert parts[0][-50:] == parts[1][:50]
    assert set(w for p in parts for w in p) == set(words)


def test_retrieval_metrics():
    m = retrieval_metrics([[(0, .9), (1, .8)], [(2, .9), (1, .5)]], ["b", {"c"}], ["a", "b", "c"], ks=(1, 2))
    assert m["recall@1"] == 0.5 and m["recall@2"] == 1.0 and m["mrr"] == 0.75


def test_not_found_metrics():
    assert not_found_metrics([.2, .9], [True, False], .5)["f1"] == 1.0


def test_evaluation_set():
    ev, kb = P.load_eval(), P.load_kb()
    assert ev["style"].value_counts().to_dict() == {"original": 150, "paraphrase": 150, "unanswerable": 50}
    assert pd.crosstab(ev["style"], ev.split).loc[:, "test"].sum() == 70
    ok = ev[~ev.is_unanswerable]
    assert ok.answer_key.isin(kb.answer_key).all()
    assert not ev[ev.is_unanswerable].focus.isin(kb.focus).any()
