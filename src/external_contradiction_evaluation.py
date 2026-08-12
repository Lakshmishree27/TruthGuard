import json
import os
import joblib
import pandas as pd

from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)


MODEL_FILE = "models/truthguard_contradiction_classifier.pkl"
TEST_FILE = "data/truthguard_external_test.json"


print("Loading TruthGuard contradiction-aware classifier...")

if not os.path.exists(MODEL_FILE):
    print("\nERROR: Model not found:")
    print(MODEL_FILE)
    raise SystemExit

classifier = joblib.load(MODEL_FILE)


print("Loading embedding model...")

embedding_model = SentenceTransformer(
    "all-MiniLM-L6-v2"
)


def normalize(text):
    return text.lower()


def calculate_similarity(text1, text2):

    embeddings = embedding_model.encode(
        [text1, text2]
    )

    score = cosine_similarity(
        [embeddings[0]],
        [embeddings[1]]
    )[0][0]

    return max(
        0.0,
        min(1.0, float(score))
    )


def detect_strong_claim(answer):

    text = normalize(answer)

    words = [
        "always",
        "never",
        "exactly",
        "guaranteed",
        "guarantees",
        "only",
        "best",
        "better",
        "100%",
        "99%",
        "one million",
        "every",
        "all",
        "none",
        "completely",
        "perfect"
    ]

    for word in words:
        if word in text:
            return 1

    return 0


def detect_negation(answer):

    text = normalize(answer)

    words = [
        "not",
        "never",
        "no",
        "does not",
        "do not",
        "cannot",
        "can't",
        "doesn't",
        "don't",
        "without"
    ]

    for word in words:
        if word in text:
            return 1

    return 0


def detect_label_conflict(evidence, answer):

    evidence_text = normalize(evidence)
    answer_text = normalize(answer)

    if (
        "labeled" in evidence_text
        and "unlabeled" in answer_text
    ):
        return 1

    if (
        "unlabeled" in evidence_text
        and "labeled" in answer_text
    ):
        return 1

    return 0


def calculate_evidence_coverage(
    evidence,
    answer
):

    evidence_words = set(
        normalize(evidence).split()
    )

    answer_words = set(
        normalize(answer).split()
    )

    if not answer_words:
        return 0.0

    common_words = (
        evidence_words.intersection(
            answer_words
        )
    )

    coverage = (
        len(common_words)
        / len(answer_words)
    )

    return max(
        0.0,
        min(1.0, float(coverage))
    )


def calculate_question_answer_similarity(
    question,
    answer
):

    return calculate_similarity(
        question,
        answer
    )


def detect_contradiction_signal(
    evidence,
    answer
):

    evidence_text = normalize(evidence)
    answer_text = normalize(answer)

    if (
        "labeled" in evidence_text
        and "unlabeled" in answer_text
    ):
        return 1

    if (
        "unlabeled" in evidence_text
        and "labeled" in answer_text
    ):
        return 1

    opposite_pairs = [

        ("plaintext", "ciphertext"),
        ("ciphertext", "plaintext"),

        ("first in first out", "last in first out"),
        ("last in first out", "first in first out"),

        ("local", "remote"),
        ("remote", "local"),

        ("increase", "decrease"),
        ("decrease", "increase"),

        ("increases", "decreases"),
        ("decreases", "increases"),

        ("enabled", "disabled"),
        ("disabled", "enabled"),

        ("allow", "deny"),
        ("deny", "allow"),

        ("accept", "reject"),
        ("reject", "accept"),

        ("true", "false"),
        ("false", "true")
    ]

    for evidence_word, answer_word in opposite_pairs:

        if (
            evidence_word in evidence_text
            and answer_word in answer_text
        ):
            return 1

    evidence_negation = detect_negation(
        evidence
    )

    answer_negation = detect_negation(
        answer
    )

    if evidence_negation != answer_negation:

        similarity = calculate_similarity(
            evidence,
            answer
        )

        if similarity >= 0.70:
            return 1

    return 0


def generate_features(
    question,
    evidence,
    answer
):

    semantic_similarity = calculate_similarity(
        answer,
        evidence
    )

    question_answer_similarity = (
        calculate_question_answer_similarity(
            question,
            answer
        )
    )

    evidence_coverage = (
        calculate_evidence_coverage(
            evidence,
            answer
        )
    )

    strong_claim = detect_strong_claim(
        answer
    )

    negation = detect_negation(
        answer
    )

    label_conflict = detect_label_conflict(
        evidence,
        answer
    )

    contradiction_signal = (
        detect_contradiction_signal(
            evidence,
            answer
        )
    )

    return [
        semantic_similarity,
        question_answer_similarity,
        evidence_coverage,
        strong_claim,
        negation,
        label_conflict,
        contradiction_signal
    ]


print("Loading external test dataset...")

if not os.path.exists(TEST_FILE):
    print("\nERROR: Test dataset not found:")
    print(TEST_FILE)
    raise SystemExit

with open(
    TEST_FILE,
    "r",
    encoding="utf-8"
) as file:

    test_data = json.load(file)


print(
    f"External test cases: {len(test_data)}"
)


feature_columns = [
    "semantic_similarity",
    "question_answer_similarity",
    "evidence_coverage",
    "strong_claim",
    "negation",
    "label_conflict",
    "contradiction_signal"
]


predictions = []
actual_labels = []


print("\nRunning contradiction-aware external evaluation...")


for index, item in enumerate(
    test_data,
    start=1
):

    question = item["question"]
    evidence = item["evidence"]
    answer = item["answer"]
    expected = item["label"]

    features = generate_features(
        question,
        evidence,
        answer
    )

    feature_data = pd.DataFrame(
        [features],
        columns=feature_columns
    )

    prediction = classifier.predict(
        feature_data
    )[0]

    predictions.append(prediction)
    actual_labels.append(expected)

    result = (
        "CORRECT"
        if prediction == expected
        else "INCORRECT"
    )

    print(
        f"Test {index:02d}: "
        f"Expected={expected:<13} "
        f"Predicted={prediction:<13} "
        f"{result}"
    )


accuracy = accuracy_score(
    actual_labels,
    predictions
)

correct = sum(
    1
    for expected, predicted
    in zip(
        actual_labels,
        predictions
    )
    if expected == predicted
)

total = len(test_data)
incorrect = total - correct


print("\n================================")
print("TRUTHGUARD CONTRADICTION-AWARE")
print("EXTERNAL EVALUATION")
print("================================")

print(
    f"\nTotal cases     : {total}"
)

print(
    f"Correct cases   : {correct}"
)

print(
    f"Incorrect cases : {incorrect}"
)

print(
    f"Accuracy        : {accuracy * 100:.2f}%"
)


print("\nClassification Report:")

print(
    classification_report(
        actual_labels,
        predictions,
        zero_division=0
    )
)


labels = [
    "CONTRADICTED",
    "INSUFFICIENT",
    "SUPPORTED"
]


matrix = confusion_matrix(
    actual_labels,
    predictions,
    labels=labels
)


print("Confusion Matrix:")

print(
    "                 "
    "CONTRADICTED  INSUFFICIENT  SUPPORTED"
)


for label, row in zip(
    labels,
    matrix
):

    print(
        f"{label:<18}"
        f"{row[0]:<14}"
        f"{row[1]:<13}"
        f"{row[2]}"
    )


print("\n================================")
print("EVALUATION COMPLETE")
print("================================")