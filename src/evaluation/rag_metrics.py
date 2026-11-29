
import re


def normalize_text(text):
    text = text.lower()
    text = re.sub(r"[^a-z0-9\s]", "", text)
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def calculate_fact_coverage(answer, expected_facts):
    if not expected_facts:
        return None

    normalized_answer = normalize_text(answer)

    matched = sum(
        1 for fact in expected_facts
        if normalize_text(fact) in normalized_answer
    )

    return matched / len(expected_facts)


def calculate_source_precision(predicted_sources, expected_sources):
    if not predicted_sources:
        return 1.0 if not expected_sources else 0.0

    predicted = set(predicted_sources)
    expected = set(expected_sources)

    return len(predicted & expected) / len(predicted)


def calculate_source_recall(predicted_sources, expected_sources):
    if not expected_sources:
        return 1.0 if not predicted_sources else 0.0

    predicted = set(predicted_sources)
    expected = set(expected_sources)

    return len(predicted & expected) / len(expected)


def calculate_abstention_accuracy(answer, answerability):

    abstention_phrases = [
        "not enough information",
        "do not contain enough information",
        "does not contain enough information",
        "answer is unavailable",
        "information is unavailable",
        "cannot determine from the provided context",
        "not available in the provided context",
        "insufficient information",
        "unable to answer from the provided context"
    ]

    normalized_answer = normalize_text(answer)

    contains_abstention = any(
        phrase in normalized_answer
        for phrase in abstention_phrases
    )

    if answerability == "unanswerable":
        return 1.0 if contains_abstention else 0.0

    return 0.0 if contains_abstention else 1.0
