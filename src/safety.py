"""HealthRAG trust and safety layer.

* input validation (empty, too long, not English)
* emergency-term notice, and a support message when a question suggests a crisis
* refusal of personal diagnosis and medication-dosing requests
* a disclaimer shown with every answer
"""
from __future__ import annotations

import re

from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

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

CRISIS_NOTICE = ("It sounds like you may be going through something very hard. You don't have to face it alone. "
                 "If you are in danger now, call your local emergency number (1122 in Pakistan, 911 in the US). "
                 "findahelpline.com lists free, confidential helplines in each country, and talking to someone "
                 "you trust can help too.")

LANGUAGE_MESSAGE = "HealthRAG currently understands English only. Please ask in English."

MAX_CHARS = 500

_EMERGENCY = [
    r"chest pain", r"heart attack", r"stroke", r"can'?t breathe", r"cannot breathe",
    r"difficulty breathing", r"short(ness)? of breath", r"unconscious", r"passed out", r"seizure",
    r"severe bleeding", r"bleeding heavily", r"overdose", r"poison", r"anaphyla", r"face (is )?drooping", r"slurred speech", r"coughing (up )?blood",
    r"vomiting blood",
]
# asking how to prevent a heart attack is not an emergency, unless the person also describes having symptoms
_PREVENTION = [r"\b(prevent|avoid|lower|reduce|risk|chances?)\b"]
_HAPPENING = [r"\b(i have|i'?m|i am|having|has|feel|now|sudden)\b"]
_CRISIS = [
    r"suicid", r"kill (myself|himself|herself|themselves)", r"self[- ]harm", r"(want|going) to die\b", r"end my life",
    r"hurt(ing)? myself", r"don'?t want to (live|be alive)",
]
_DIAGNOSIS = [
    r"\bdo i have\b", r"\bwhat do i have\b", r"\bwhat'?s wrong with me\b", r"\bdiagnose me\b",
    r"\bam i (sick|ill|infected|pregnant|dying)\b", r"\bis it (cancer|serious)\b.*\bmy\b",
    r"\b(could|is|might) (this|it|my)\b.*\bbe (cancer|a tumou?r|diabetes|serious)\b", r"\bwhat (disease|illness|condition) do i have\b",
    r"\bmy (symptoms|test results?|report)\b.*\bmean\b",
]
_DOSING = [
    r"\bhow (much|many)\b.*\b(mg|milligrams?|pills?|tablets?|capsules?|dose|doses|dosage)\b",
    r"\bhow much\b(?!.*\b(water|fluid|exercise|sleep|salt|sugar|fib(er|re))\b).*\b(should|can|do) (i|we|he|she|they|my \w+) (take|give|use)\b",
    r"\b(dose|dosage)\b.*\b(of|for|should|can|is|safe)\b", r"\b(right|correct|safe|maximum|max|daily) (dose|dosage)\b",
    r"\bcan i take\b.*\b(mg|pills?|tablets?)\b", r"\b(what|which) (medicine|medication|drug|tablet|antibiotic)s? should i take\b",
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
        return LANGUAGE_MESSAGE
    return None


_ENGLISH_CUE = re.compile(r"\b(the|of|is|are|what|whats|how|why|does|do|can|with|symptoms?|treatment|causes?)\b")


# frequent small words of Spanish, French, German and Roman Urdu that are not English words
_OTHER_LANGUAGE = set("los las del el una por para como cuales que qué cuáles les des une est sont quels quelles pour dans "
                      "der das und ist ich wie wird bei sind kya hai hain ka ki ke ko mujhe mein kaise kyun aur se ho".split())


def looks_english(q: str, vocabulary) -> bool:
    """Catch other languages written in Latin letters (German, Roman Urdu, ...): most words of an
    English question are common English words or occur in the knowledge base."""
    words = re.findall(r"[a-z]{2,}", q.lower())
    if len(words) < 3:
        return True
    cue = bool(_ENGLISH_CUE.search(q.lower()))
    if not cue and len(_OTHER_LANGUAGE & set(re.findall(r"\w+", q.lower()))) >= 2:
        return False
    known = sum(w in ENGLISH_STOP_WORDS or w in vocabulary for w in words)
    return known / len(words) > 0.34 or cue


def check(q: str) -> dict:
    """Classify a question for the safety layer."""
    t = q.lower()
    return {
        "crisis": _any(_CRISIS, t),
        "emergency": _any(_EMERGENCY, t) and (not _any(_PREVENTION, t) or _any(_HAPPENING, t)),
        "diagnosis": _any(_DIAGNOSIS, t),
        "dosing": _any(_DOSING, t),
    }
