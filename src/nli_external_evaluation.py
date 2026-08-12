import json
import os

from transformers import pipeline

from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)


# ============================================================
# FILE
# ============================================================

TEST_FILE = "data/truthguard_external_test.json"


# ============================================================
# LOAD NLI MODEL
# ============================================================

print("Loading TruthGuard NLI model...")

classifier = pipeline(
    "text-classification",
    model="facebook/bart-large-mnli"
)


# ============================================================
# NLI VERIFICATION
# ============================================================

def verify_relationship(evidence, answer):

    result = classifier(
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

    if (
        contradiction >= entailment
        and contradiction >= neutral
    ):

        relationship = "CONTRADICTED"

    elif (
        entailment >= contradiction
        and entailment >= neutral
    ):

        relationship = "SUPPORTED"

    else:

        relationship = "INSUFFICIENT"

    return relationship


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
# EVALUATION
# ============================================================

predictions = []

actual_labels = []


print("\nRunning NLI external evaluation...")


for index, item in enumerate(
    test_data,
    start=1
):

    evidence = item["evidence"]

    answer = item["answer"]

    expected = item["label"]


    prediction = verify_relationship(
        evidence,
        answer
    )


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
# RESULTS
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


print("\n================================")
print("TRUTHGUARD NLI EXTERNAL")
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
print("NLI EXTERNAL EVALUATION COMPLETE")
print("================================")