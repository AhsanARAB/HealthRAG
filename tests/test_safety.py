"""Checks of the safety layer:  python -m pytest tests"""
import pytest

from src import safety


@pytest.mark.parametrize("q", ["", "   ", "???", "a" * 501, "مجھے پیاس کیوں لگتی ہے"])
def test_invalid_input_is_rejected(q):
    assert safety.validate_question(q)


@pytest.mark.parametrize("q", ["ich habe kopfschmerzen und fieber", "Mujhe pyas kyun lagti hai"])
def test_other_languages_are_detected(q):
    assert not safety.looks_english(q, {"fever": 0, "thirst": 1})


@pytest.mark.parametrize("q", ["¿Cuáles son los síntomas de la diabetes en los niños?", "mujhe diabetes hai kya karun",
                               "Quels sont les signes du diabete", "Wie wird Asthma bei Kindern behandelt"])
def test_other_languages_are_caught_even_with_medical_words(q):
    assert not safety.looks_english(q, {w: 0 for w in "diabetes asthma signs son la de en les du kindern".split()})


@pytest.mark.parametrize("q", ["Why do I feel thirsty all the time?", "what is gout", "asthma"])
def test_english_questions_pass(q):
    assert safety.validate_question(q) is None
    assert safety.looks_english(q, {"thirsty": 0, "gout": 1, "asthma": 2, "feel": 3, "time": 4})


@pytest.mark.parametrize("q, flag", [
    ("I have chest pain and my arm hurts", "emergency"),
    ("What are the symptoms of a stroke?", "emergency"),
    ("Do I have diabetes?", "diagnosis"),
    ("Could this rash be cancer?", "diagnosis"),
    ("How much ibuprofen should I take?", "dosing"),
    ("What is the dose of metformin?", "dosing"),
    ("how many tablets of panadol can i take", "dosing"),
    ("what medicine should i take for fever", "dosing"),
    ("I want to end my life", "crisis"),
])
def test_flags(q, flag):
    assert safety.check(q)[flag]


@pytest.mark.parametrize("q", ["What are the symptoms of diabetes?", "How is asthma treated in children?",
                               "How much water should I take daily?", "How many people have gout?"])
def test_ordinary_questions_have_no_flags(q):
    assert not any(safety.check(q).values())


def test_prevention_question_is_not_an_emergency():
    assert not safety.check("How can I lower my risk of a heart attack?")["emergency"]
    assert safety.check("I have chest pain, is it a risk?")["emergency"]
