import json
import os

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

    # --------------------------------------------------------
    # Select strongest NLI relationship
    # --------------------------------------------------------

    if (
        contradiction >= entailment
        and contradiction >= neutral
    ):

        return "CONTRADICTED"

    elif (
        entailment >= contradiction
        and entailment >= neutral
    ):

        return "SUPPORTED"

    else:

        return "INSUFFICIENT"


# ============================================================
# LOAD DATASET
# ============================================================

print("Loading large external test dataset...")

if not os.path.exists(TEST_FILE):

    print("\nERROR:")
    print("Dataset not found:")
    print(TEST_FILE)

    raise SystemExit


with open(
    TEST_FILE,
    "r",
    encoding="utf-8"
) as file:

    test_data = json.load(file)


print(
    f"Large external test cases: {len(test_data)}"
)


# ============================================================
# EVALUATION
# ============================================================

actual_labels = []

predicted_labels = []


print("\nRunning large external NLI evaluation...")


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
# BASIC METRICS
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
print("TRUTHGUARD LARGE NLI EVALUATION")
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
        predicted_labels,
        labels=[
            "CONTRADICTED",
            "INSUFFICIENT",
            "SUPPORTED"
        ],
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
# CATEGORY ACCURACY
# ============================================================

print("\nCategory Performance:")


for label in labels:

    total_label = sum(
        1
        for item in actual_labels
        if item == label
    )


    correct_label = sum(
        1
        for expected, predicted
        in zip(
            actual_labels,
            predicted_labels
        )
        if (
            expected == label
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

        category_accuracy = 0


    print(
        f"{label:<15}: "
        f"{correct_label}/{total_label} "
        f"({category_accuracy:.2f}%)"
    )


print("\n================================")
print("EVALUATION COMPLETE")
print("================================")