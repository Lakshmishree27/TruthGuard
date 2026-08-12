import json
import os

import joblib
import pandas as pd

from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.metrics import classification_report, confusion_matrix


# ============================================================
# FILES
# ============================================================

MODEL_FILE = "models/truthguard_diverse_classifier.pkl"

TEST_FILE = "data/truthguard_external_test.json"


# ============================================================
# LOAD MODEL
# ============================================================

print("Loading TruthGuard ML classifier...")

if not os.path.exists(MODEL_FILE):

    print("\nERROR: Model not found:")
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
# SEMANTIC SIMILARITY
# ============================================================

def calculate_similarity(answer, evidence):

    embeddings = embedding_model.encode(
        [answer, evidence]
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
# STRONG CLAIM DETECTION
# ============================================================

def detect_strong_claim(answer):

    text = answer.lower()

    strong_words = [
        "always",
        "never",
        "exactly",
        "guaranteed",
        "only",
        "99%",
        "100%",
        "one million",
        "perfect",
        "every"
    ]

    for word in strong_words:

        if word in text:
            return 1

    return 0


# ============================================================
# NEGATION DETECTION
# ============================================================

def detect_negation(answer):

    text = answer.lower()

    negation_words = [
        "not",
        "never",
        "no",
        "does not",
        "do not",
        "cannot",
        "can't",
        "doesn't",
        "don't"
    ]

    for word in negation_words:

        if word in text:
            return 1

    return 0


# ============================================================
# LABEL CONFLICT
# ============================================================

def detect_label_conflict(evidence, answer):

    evidence_text = evidence.lower()
    answer_text = answer.lower()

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
# GENERATE FEATURES
# ============================================================

def generate_features(evidence, answer):

    similarity = calculate_similarity(
        answer,
        evidence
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
        similarity,
        strong_claim,
        negation,
        label_conflict
    ]


# ============================================================
# LOAD EXTERNAL TEST DATA
# ============================================================

print("Loading external test dataset...")

if not os.path.exists(TEST_FILE):

    print("\nERROR: External test dataset not found:")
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
# EVALUATION
# ============================================================

feature_columns = [
    "semantic_similarity",
    "strong_claim",
    "negation",
    "label_conflict"
]


predictions = []
actual_labels = []


print("\nRunning external evaluation...")


for index, item in enumerate(
    test_data,
    start=1
):

    evidence = item["evidence"]

    answer = item["answer"]

    expected = item["label"]


    features = generate_features(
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


    result = "CORRECT" if prediction == expected else "INCORRECT"


    print(
        f"Test {index:02d}: "
        f"Expected={expected:<13} "
        f"Predicted={prediction:<13} "
        f"{result}"
    )


# ============================================================
# OVERALL ACCURACY
# ============================================================

correct = sum(
    1
    for expected, predicted
    in zip(actual_labels, predictions)
    if expected == predicted
)


total = len(test_data)

incorrect = total - correct

accuracy = (
    correct / total
    if total > 0
    else 0
)


# ============================================================
# FINAL RESULTS
# ============================================================

print("\n================================")
print("TRUTHGUARD EXTERNAL EVALUATION")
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


print("Confusion Matrix:")

matrix = confusion_matrix(
    actual_labels,
    predictions,
    labels=labels
)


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
print("EXTERNAL EVALUATION COMPLETE")
print("================================")