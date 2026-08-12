import json
import os
import re

from transformers import pipeline

from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)


# ============================================================
# CONFIGURATION
# ============================================================

TEST_FILE = "data/truthguard_large_external_test.json"


# ============================================================
# LOAD NLI MODEL
# ============================================================

print("Loading TruthGuard Hybrid NLI model...")

nli_classifier = pipeline(
    "text-classification",
    model="facebook/bart-large-mnli"
)


# ============================================================
# NORMALIZE TEXT
# ============================================================

def normalize(text):

    text = text.lower()

    text = re.sub(
        r"[^a-z0-9\s%]",
        " ",
        text
    )

    text = re.sub(
        r"\s+",
        " ",
        text
    ).strip()

    return text


# ============================================================
# STRONG CLAIM DETECTION
# ============================================================

def detect_strong_claim(answer):

    text = normalize(answer)

    strong_words = [
        "always",
        "never",
        "exactly",
        "guaranteed",
        "only",
        "best",
        "better",
        "perfect",
        "100%",
        "99%",
        "one million"
    ]

    for word in strong_words:

        if word in text:
            return 1

    return 0


# ============================================================
# NEGATION DETECTION
# ============================================================

def detect_negation(answer):

    text = normalize(answer)

    negation_words = [
        "not",
        "never",
        "no",
        "cannot",
        "can't",
        "does not",
        "do not",
        "did not",
        "doesn't",
        "don't"
    ]

    for word in negation_words:

        if word in text:
            return 1

    return 0


# ============================================================
# CONTRADICTION SIGNAL
# ============================================================

def detect_contradiction_signal(
    evidence,
    answer
):

    evidence_text = normalize(evidence)

    answer_text = normalize(answer)

    # --------------------------------------------------------
    # Labeled / unlabeled
    # --------------------------------------------------------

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

    # --------------------------------------------------------
    # Opposite concepts
    # --------------------------------------------------------

    opposite_pairs = [

        ("first in first out", "last in first out"),
        ("last in first out", "first in first out"),

        ("plaintext", "ciphertext"),
        ("ciphertext", "plaintext"),

        ("reliable", "unreliable"),
        ("unreliable", "reliable"),

        ("ordered", "unordered"),
        ("unordered", "ordered"),

        ("connected", "connectionless"),
        ("connectionless", "connected"),

        ("increases", "reduces"),
        ("reduces", "increases"),

        ("allows", "prevents"),
        ("prevents", "allows")
    ]

    for evidence_term, answer_term in opposite_pairs:

        if (
            evidence_term in evidence_text
            and answer_term in answer_text
        ):
            return 1

    return 0


# ============================================================
# NLI ANALYSIS
# ============================================================

def analyze_nli(
    evidence,
    answer
):

    result = nli_classifier(
        {
            "text": evidence,
            "text_pair": answer
        },
        top_k=None
    )

    scores = {
        item["label"].upper(): item["score"]
        for item in result
    }

    entailment = scores.get(
        "ENTAILMENT",
        0.0
    )

    contradiction = scores.get(
        "CONTRADICTION",
        0.0
    )

    neutral = scores.get(
        "NEUTRAL",
        0.0
    )

    return (
        entailment,
        contradiction,
        neutral
    )


# ============================================================
# HYBRID VERIFICATION
# ============================================================

def hybrid_verify(
    evidence,
    answer
):

    entailment, contradiction, neutral = analyze_nli(
        evidence,
        answer
    )

    strong_claim = detect_strong_claim(
        answer
    )

    negation = detect_negation(
        answer
    )

    contradiction_signal = detect_contradiction_signal(
        evidence,
        answer
    )

    # --------------------------------------------------------
    # Rule 1: Explicit contradiction signal
    # --------------------------------------------------------

    if contradiction_signal == 1:

        relation = "CONTRADICTED"

    # --------------------------------------------------------
    # Rule 2: Strong unsupported claim
    # --------------------------------------------------------

    elif (
        strong_claim == 1
        and neutral > contradiction
        and neutral > entailment
    ):

        relation = "INSUFFICIENT"

    # --------------------------------------------------------
    # Rule 3: NLI contradiction
    # --------------------------------------------------------

    elif (
        contradiction > entailment
        and contradiction > neutral
    ):

        relation = "CONTRADICTED"

    # --------------------------------------------------------
    # Rule 4: NLI entailment
    # --------------------------------------------------------

    elif (
        entailment > contradiction
        and entailment > neutral
    ):

        relation = "SUPPORTED"

    # --------------------------------------------------------
    # Rule 5: Neutral
    # --------------------------------------------------------

    else:

        relation = "INSUFFICIENT"

    return relation


# ============================================================
# CHECK DATASET
# ============================================================

if not os.path.exists(TEST_FILE):

    print("\nERROR:")
    print("Dataset not found:")
    print(TEST_FILE)

    raise SystemExit


# ============================================================
# LOAD DATASET
# ============================================================

print("Loading large external test dataset...")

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

actual_labels = []

predicted_labels = []


print("\nRunning Hybrid external evaluation...")


for index, item in enumerate(
    test_data,
    start=1
):

    evidence = item["evidence"]

    answer = item["answer"]

    expected = item["label"]


    prediction = hybrid_verify(
        evidence,
        answer
    )


    actual_labels.append(
        expected
    )

    predicted_labels.append(
        prediction
    )


    if prediction == expected:

        status = "CORRECT"

    else:

        status = "INCORRECT"


    print(
        f"Test {index:03d}: "
        f"Expected={expected:<13} "
        f"Predicted={prediction:<13} "
        f"{status}"
    )


# ============================================================
# CALCULATE RESULTS
# ============================================================

total = len(test_data)

correct = sum(
    1
    for expected, predicted
    in zip(
        actual_labels,
        predicted_labels
    )
    if expected == predicted
)

incorrect = total - correct

accuracy = accuracy_score(
    actual_labels,
    predicted_labels
)


# ============================================================
# FINAL RESULTS
# ============================================================

print("\n================================")
print("TRUTHGUARD HYBRID EVALUATION")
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

labels = [
    "CONTRADICTED",
    "INSUFFICIENT",
    "SUPPORTED"
]

print("\nClassification Report:")

print(
    classification_report(
        actual_labels,
        predicted_labels,
        labels=labels,
        zero_division=0
    )
)


# ============================================================
# CONFUSION MATRIX
# ============================================================

matrix = confusion_matrix(
    actual_labels,
    predicted_labels,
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


# ============================================================
# CATEGORY PERFORMANCE
# ============================================================

print("\nCategory Performance:")

for label in labels:

    total_label = sum(
        1
        for actual in actual_labels
        if actual == label
    )

    correct_label = sum(
        1
        for actual, predicted
        in zip(
            actual_labels,
            predicted_labels
        )
        if (
            actual == label
            and predicted == label
        )
    )

    if total_label > 0:

        category_accuracy = (
            correct_label
            / total_label
            * 100
        )

    else:

        category_accuracy = 0.0

    print(
        f"{label:<15}: "
        f"{correct_label}/{total_label} "
        f"({category_accuracy:.2f}%)"
    )


print("\n================================")
print("HYBRID EVALUATION COMPLETE")
print("================================")