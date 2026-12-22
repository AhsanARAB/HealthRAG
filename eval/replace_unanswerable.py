"""Replace "unanswerable" questions whose topic is covered by the knowledge base after all.

The 50 held-out topics were picked because their exact name never appears in the knowledge
base. A check before any experiment was run showed that 12 of them are still covered under
another name or by a broader page (for example "Hepatocellular carcinoma, childhood" by
"Childhood Liver Cancer"), so "not found" would be the wrong label. They are swapped for
topics that neither the name, the synonyms nor the listed keywords can find in the
knowledge base. Question ids and the dev/test split stay the same.

Usage:  python eval/replace_unanswerable.py      (safe to run again: it changes nothing twice)
"""
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
DRAFT = ROOT / "eval" / "eval_set_draft.csv"

# eval_id: (why the old topic is covered, new focus, keywords that must be absent, new question)
SWAPS = {
    "Q302": ("Duane syndrome type 2", "Whiplash", ["whiplash", "neck sprain"],
             "What is the neck injury people get when a car is hit from behind?"),
    "Q304": ("HIV/AIDS pages", "Tourette Syndrome", ["tourette"],
             "What is the condition that makes people twitch or blurt out sounds they can't control?"),
    "Q310": ("Kluver-Bucy page", "Meralgia Paresthetica", ["meralgia"],
             "Why would the outer side of my thigh tingle, burn and go numb?"),
    "Q314": ("Charcot-Marie-Tooth pages", "Pyomyositis", ["pyomyositis"],
             "What is a bacterial infection inside the large muscles called and what is it like?"),
    "Q315": ("Amyotrophic lateral sclerosis pages", "Erythromelalgia", ["erythromelalgia"],
             "What is the rare condition with attacks of burning, hot, red feet and hands?"),
    "Q319": ("pages on communication disorders", "Drowning", ["drown"],
             "How can I keep children safe from going under in a pool or bath?"),
    "Q322": ("Childhood Liver Cancer", "Parathyroid Cancer", ["parathyroid cancer"],
             "What is cancer of the small calcium-controlling glands in the neck?"),
    "Q323": ("Renal tubular acidosis with deafness", "Angelman syndrome", ["angelman"],
             "What is Angelman syndrome in children?"),
    "Q327": ("diabetic retinopathy passages", "Cystocele", ["cystocele", "prolapsed bladder"],
             "What does it mean when a woman's bladder drops down into the vagina?"),
    "Q330": ("Bartter syndrome", "Sydenham Chorea", ["sydenham"],
             "What are the jerky movements some children get after a strep throat infection?"),
    "Q343": ("Hystrix-like ichthyosis with deafness", "Bronchopulmonary Dysplasia", ["bronchopulmonary dysplasia"],
             "What is the long-term lung problem premature babies can get after being on a breathing machine?"),
    "Q344": ("Viral Hepatitis: A through E", "Parasites - Enterobiasis (also known as Pinworm Infection)",
             ["pinworm", "enterobiasis"], "What are the tiny white worms that make a child's bottom itch at night?"),
}


def main():
    ev = pd.read_csv(DRAFT)
    allqa = pd.read_parquet(ROOT / "data" / "medquad_all.parquet")
    kb = pd.read_parquet(ROOT / "data" / "kb_pairs.parquet")
    held = pd.read_parquet(ROOT / "data" / "heldout_pairs.parquet")
    text = "\n".join((kb.focus + ": " + kb.answer).str.lower())
    for eid, (_, focus, keywords, question) in SWAPS.items():
        i = ev.index[ev.eval_id == eid][0]
        if ev.at[i, "focus"] == focus:
            continue
        found = [k for k in keywords if k in text]
        if found:
            raise SystemExit(f"{eid}: {found} found in the knowledge base")
        rows = allqa[allqa.focus == focus]
        rows = rows[rows.collection == rows.collection.iloc[0]]
        r = rows.iloc[0]
        held = pd.concat([held[held.focus != ev.at[i, "focus"]], rows[held.columns]], ignore_index=True)
        for col, val in {"eval_question": question, "medquad_question": r.question, "qtype": r.qtype, "focus": focus,
                         "collection": r.collection, "url": r.url, "qid": r.qid, "reference_answer": r.answer}.items():
            ev.at[i, col] = val
        print(f"{eid}: now {focus} ({r.collection})")
    ev.to_csv(DRAFT, index=False)
    held.to_parquet(ROOT / "data" / "heldout_pairs.parquet", index=False)
    print("held-out topics:", held.focus.nunique())


if __name__ == "__main__":
    main()
