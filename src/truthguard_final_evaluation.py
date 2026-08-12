import json

from truthguard_engine import verify


# ============================================================
# CONFIGURATION
# ============================================================

TEST_FILE = "data/truthguard_large_external_test.json"


# ============================================================
# LOAD DATASET
# ============================================================

print("Loading TruthGuard final test dataset...")

with open(
    TEST_FILE,
    "r",
    encoding="utf-8"
) as f:

    dataset = json.load(f)


print(
    f"Test cases: {len(dataset)}"
)


# ============================================================
# EVALUATION
# ============================================================

print()
print("================================")
print("TRUTHGUARD FINAL EVALUATION")
print("================================")

print()
print("Running final evaluation...")


correct = 0
incorrect = 0

results = []


for index, case in enumerate(
    dataset,
    start=1
):

    evidence = case["evidence"]
    answer = case["answer"]
    expected = case["label"]

    result = verify(
        evidence,
        answer
    )

    predicted = result["relation"]

    is_correct = (
        predicted == expected
    )

    if is_correct:
        correct += 1
        status = "CORRECT"
    else:
        incorrect += 1
        status = "INCORRECT"

    results.append(
        {
            "id": case["id"],
            "expected": expected,
            "predicted": predicted,
            "correct": is_correct
        }
    )

    print(
        f"Test {index:03d}: "
        f"Expected={expected:<15} "
        f"Predicted={predicted:<15} "
        f"{status}"
    )


# ============================================================
# ACCURACY
# ============================================================

total = len(dataset)

accuracy = (
    correct / total
) * 100


print()
print("================================")
print("FINAL RESULTS")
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
    f"Accuracy        : {accuracy:.2f}%"
)


# ============================================================
# CATEGORY PERFORMANCE
# ============================================================

categories = [
    "SUPPORTED",
    "CONTRADICTED",
    "INSUFFICIENT"
]


print()
print("Category Performance:")


for category in categories:

    category_cases = [
        r for r in results
        if r["expected"] == category
    ]

    category_correct = [
        r for r in category_cases
        if r["correct"]
    ]

    category_total = len(
        category_cases
    )

    category_accuracy = (
        len(category_correct)
        / category_total
        * 100
    )

    print(
        f"{category:<15}: "
        f"{len(category_correct)}/"
        f"{category_total} "
        f"({category_accuracy:.2f}%)"
    )


# ============================================================
# SHOW ERRORS
# ============================================================

print()
print("================================")
print("INCORRECT CASES")
print("================================")


errors = [
    r for r in results
    if not r["correct"]
]


if len(errors) == 0:

    print(
        "\nNo incorrect cases."
    )

else:

    for error in errors:

        case = next(
            item
            for item in dataset
            if item["id"] == error["id"]
        )

        print()
        print(
            f"ID        : {case['id']}"
        )

        print(
            f"Question  : {case['question']}"
        )

        print(
            f"Evidence  : {case['evidence']}"
        )

        print(
            f"Answer    : {case['answer']}"
        )

        print(
            f"Expected  : {error['expected']}"
        )

        print(
            f"Predicted : {error['predicted']}"
        )


print()
print("================================")
print("EVALUATION COMPLETED")
print("================================")