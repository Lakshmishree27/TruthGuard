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


# ============================================================
# FILES
# ============================================================

MODEL_FILE = "models/truthguard_advanced_classifier.pkl"

TEST_FILE = "data/truthguard_external_test.json"


# ============================================================
# LOAD MODEL
# ============================================================

print("Loading TruthGuard advanced ML classifier...")

if not os.path.exists(MODEL_FILE):
    print("\nERROR: Advanced model not found:")
    print(MODEL_FILE)
    raise SystemExit

classifier = joblib.load(MODEL_FILE)


# ============================================================
# LOAD EMBEDDING MODEL
# ============================================================

print("Loading embedding model...")

embedding_model = SentenceTransformer(
    "all-MiniLM-L6-v2"
)


# ============================================================
# TEXT NORMALIZATION
# ============================================================

def normalize(text):

    return text.lower()


# ============================================================
# SEMANTIC SIMILARITY
# ============================================================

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


# ============================================================
# STRONG CLAIM
# ============================================================

def detect_strong_claim(answer):

    text = normalize(answer)

    strong_words = [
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

    for word in strong_words:

        if word in text:
            return 1

    return 0


# ============================================================
# NEGATION
# ============================================================

def detect_negation(answer):

    text = normalize(answer)

    negation_words = [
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

    for word in negation_words:

        if word in text:
            return 1

    return 0


# ============================================================
# LABEL CONFLICT
# ============================================================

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


# ============================================================
# EVIDENCE COVERAGE
# ============================================================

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


# ============================================================
# QUESTION-ANSWER SIMILARITY
# ============================================================

def calculate_question_answer_similarity(
    question,
    answer
):

    return calculate_similarity(
        question,
        answer
    )


# ============================================================
# GENERATE ADVANCED FEATURES
# ============================================================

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

    return [
        semantic_similarity,
        question_answer_similarity,
        evidence_coverage,
        strong_claim,
        negation,
        label_conflict
    ]


# ============================================================
# LOAD EXTERNAL DATASET
# ============================================================

print("Loading external test dataset...")

if not os.path.exists(TEST_FILE):

    print("\nERROR: External dataset not found:")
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


# ============================================================
# FEATURE NAMES
# ============================================================

feature_columns = [

    "semantic_similarity",

    "question_answer_similarity",

    "evidence_coverage",

    "strong_claim",

    "negation",

    "label_conflict"
]


# ============================================================
# RUN EVALUATION
# ============================================================

predictions = []

actual_labels = []


print("\nRunning advanced external evaluation...")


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


    predictions.append(
        prediction
    )

    actual_labels.append(
        expected
    )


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


# ============================================================
# ACCURACY
# ============================================================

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


# ============================================================
# FINAL RESULTS
# ============================================================

print("\n================================")
print("TRUTHGUARD ADVANCED EXTERNAL")
print("EVALUATION")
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


# ============================================================
# CLASSIFICATION REPORT
# ============================================================

print("\nClassification Report:")

print(
    classification_report(
        actual_labels,
        predictions,
        zero_division=0
    )
)


# ============================================================
# CONFUSION MATRIX
# ============================================================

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
print("ADVANCED EXTERNAL EVALUATION")
print("COMPLETE")
print("================================")