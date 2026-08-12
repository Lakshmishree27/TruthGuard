import json
from pathlib import Path


# -----------------------------
# Load test cases
# -----------------------------

BASE_DIR = Path(__file__).resolve().parent.parent
TEST_FILE = BASE_DIR / "data" / "test_cases.json"

with open(TEST_FILE, "r", encoding="utf-8") as file:
    test_cases = json.load(file)


# -----------------------------
# Count test case types
# -----------------------------

total = len(test_cases)

supported = 0
contradicted = 0

for case in test_cases:

    if case["expected_type"] == "SUPPORTED":
        supported += 1

    elif case["expected_type"] == "CONTRADICTED":
        contradicted += 1


# -----------------------------
# Results
# -----------------------------

print("TruthGuard Evaluation")
print("=====================")

print(f"Total test cases    : {total}")
print(f"Supported cases     : {supported}")
print(f"Contradicted cases  : {contradicted}")

print("\nDataset composition:")
print("====================")

supported_percentage = (supported / total) * 100
contradicted_percentage = (contradicted / total) * 100

print(f"SUPPORTED    : {supported_percentage:.2f}%")
print(f"CONTRADICTED : {contradicted_percentage:.2f}%")

print("\nEvaluation dataset is ready for automated testing.")