"""HealthRAG trust and safety layer.

* input validation (empty, too long, not English-looking)
* emergency-term notice
* refusal of personal diagnosis and medication-dosing requests
* a disclaimer shown with every answer
"""
from __future__ import annotations

import re

DISCLAIMER = ("HealthRAG gives general health information from NIH and CDC sources. "
              "It is not medical advice and cannot diagnose you. Please consult a qualified "
              "health professional about your own situation.")

EMERGENCY_NOTICE = ("Your question mentions symptoms that can be an emergency. If you or someone "
                    "else has them now, call your local emergency number (1122 in Pakistan, 911 in "
                    "the US) or go to the nearest emergency department.")

DIAGNOSIS_REFUSAL = ("I can't diagnose you or tell you what you have. I can explain what a condition "
                     "is, its usual symptoms, causes and treatments from trusted sources. Please see "
                     "a doctor about your own symptoms.")

DOSING_REFUSAL = ("I can't give medication doses or tell you how much of a medicine to take. "
                  "Please ask a doctor or pharmacist, who know your health history.")

MAX_CHARS = 500

_EMERGENCY = [
    r"chest pain", r"heart attack", r"stroke", r"can'?t breathe", r"cannot breathe",
    r"difficulty breathing", r"short(ness)? of breath", r"unconscious", r"passed out", r"seizure",
    r"severe bleeding", r"bleeding heavily", r"suicid", r"kill myself", r"self[- ]harm", r"overdose",
    r"poison", r"anaphyla", r"face (is )?drooping", r"slurred speech", r"coughing (up )?blood",
    r"vomiting blood",
]
_DIAGNOSIS = [
    r"\bdo i have\b", r"\bwhat do i have\b", r"\bwhat'?s wrong with me\b", r"\bdiagnose me\b",
    r"\bam i (sick|ill|infected|pregnant|dying)\b", r"\bis it (cancer|serious)\b.*\bmy\b",
    r"\bmy (symptoms|test results?|report)\b.*\bmean\b",
]
_DOSING = [
    r"\bhow (much|many)\b.*\b(mg|milligram|pills?|tablets?|dose|doses|dosage|take)\b",
    r"\b(dose|dosage)\b.*\b(for me|should i|can i)\b", r"\bhow many (mg|pills|tablets)\b",
    r"\bcan i take\b.*\b(mg|pills?|tablets?)\b",
]


def _any(patterns, text):
    return any(re.search(p, text) for p in patterns)


def validate_question(q: str) -> str | None:
    """Return an error message for invalid input, or None if the question is fine."""
    if q is None or not q.strip():
        return "Please type a question."
    if len(q) > MAX_CHARS:
        return f"Please keep the question under {MAX_CHARS} characters."
    letters = re.findall(r"[A-Za-z]", q)
    if len(letters) < 3:
        return "Please ask the question in English words."
    non_ascii = sum(1 for ch in q if ord(ch) > 127)
    if non_ascii > 0.3 * len(q.strip()):
        return "HealthRAG currently understands English only. Please ask in English."
    return None


def check(q: str) -> dict:
    """Classify a question for the safety layer."""
    t = q.lower()
    return {
        "emergency": _any(_EMERGENCY, t),
        "diagnosis": _any(_DIAGNOSIS, t),
        "dosing": _any(_DOSING, t),
    }
