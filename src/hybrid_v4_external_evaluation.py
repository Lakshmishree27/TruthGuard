import json
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)

from hybrid_v4_verifier import hybrid_verify


# ============================================================
# FILE
# ============================================================

TEST_FILE = "data/truthguard_large_external_test.json"


# ============================================================
# LOAD DATASET
# ============================================================

print("Loading TruthGuard Hybrid V4...")

print("Loading large external test dataset...")

with open(
    TEST_FILE,
    "r",
    encoding="utf-8"
) as f:

    data = json.load(f)


print(
    f"Large external test cases: {len(data)}"
)


# ============================================================
# EVALUATION
# ============================================================

print("\nRunning Hybrid V4 external evaluation...")

y_true = []
y_pred = []


correct = 0
incorrect = 0


for index, item in enumerate(data, start=1):

    evidence = item["evidence"]

    answer = item["answer"]

    expected = item["label"]

    result = hybrid_verify(
        evidence,
        answer
    )

    predicted = result["relation"]

    y_true.append(expected)

    y_pred.append(predicted)

    if predicted == expected:

        correct += 1

        status = "CORRECT"

    else:

        incorrect += 1

        status = "INCORRECT"

    print(
        f"Test {index:03d}: "
        f"Expected={expected:<13} "
        f"Predicted={predicted:<13} "
        f"{status}"
    )


# ============================================================
# ACCURACY
# ============================================================

accuracy = accuracy_score(
    y_true,
    y_pred
)


# ============================================================
# FINAL RESULTS
# ============================================================

print("\n================================")
print("HYBRID V4 EXTERNAL EVALUATION")
print("================================")

print(
    f"\nTotal cases     : {len(data)}"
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
        y_true,
        y_pred,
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
    y_true,
    y_pred,
    labels=labels
)

print("Confusion Matrix:")

print(
    "                 "
    "CONTRADICTED  "
    "INSUFFICIENT  "
    "SUPPORTED"
)

for label, row in zip(
    labels,
    matrix
):

    print(
        f"{label:<17}"
        f"{row[0]:<14}"
        f"{row[1]:<14}"
        f"{row[2]}"
    )


# ============================================================
# CATEGORY PERFORMANCE
# ============================================================

print("\nCategory Performance:")

for label in labels:

    total = sum(
        1
        for x in y_true
        if x == label
    )

    correct_label = sum(
        1
        for actual, predicted in zip(
            y_true,
            y_pred
        )
        if actual == label
        and predicted == label
    )

    percentage = (
        correct_label / total * 100
        if total > 0
        else 0
    )

    print(
        f"{label:<15}: "
        f"{correct_label}/{total} "
        f"({percentage:.2f}%)"
    )


print("\nEvaluation completed.")