import json
from pathlib import Path

from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity

import sys
from pathlib import Path

SRC_DIR = Path(__file__).resolve().parent

if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from contradiction_detector import detect_contradiction
from tps import calculate_tps


# ==========================================
# Paths
# ==========================================

BASE_DIR = Path(__file__).resolve().parent.parent

TEST_FILE = BASE_DIR / "data" / "test_cases.json"


# ==========================================
# Load embedding model
# ==========================================

embedding_model = SentenceTransformer(
    "all-MiniLM-L6-v2"
)


# ==========================================
# Load test dataset
# ==========================================

with open(
    TEST_FILE,
    "r",
    encoding="utf-8"
) as file:

    test_cases = json.load(file)


# ==========================================
# Semantic similarity
# ==========================================

def calculate_similarity(
    answer,
    evidence
):

    answer_embedding = embedding_model.encode(
        [answer]
    )

    evidence_embedding = embedding_model.encode(
        [evidence]
    )

    score = cosine_similarity(
        answer_embedding,
        evidence_embedding
    )[0][0]

    return max(
        0.0,
        min(1.0, float(score))
    )


# ==========================================
# Decision
# ==========================================

def make_decision(tps):

    if tps >= 0.80:

        return "VERIFIED"

    elif tps >= 0.60:

        return "WARNING"

    else:

        return "REJECT"


# ==========================================
# Evaluation
# ==========================================

if __name__ == "__main__":

    print("================================")
    print("TRUTHGUARD INTEGRATED EVALUATION")
    print("================================")

    total = len(test_cases)

    correct = 0

    supported_total = 0
    contradicted_total = 0
    insufficient_total = 0

    supported_correct = 0
    contradicted_correct = 0
    insufficient_correct = 0

    for i, case in enumerate(
        test_cases,
        start=1
    ):

        question = case["question"]
        evidence = case["evidence"]
        expected = case["expected_type"]

        # ----------------------------------
        # Determine answer to evaluate
        # ----------------------------------

        if "expected_answer" in case:

            answer = case["expected_answer"]

        else:

            answer = evidence

        print(f"\nTest Case {i}")
        print("----------------")
        print(f"Question: {question}")
        print(f"Expected: {expected}")

        print("\nAnswer:")
        print(answer)

        # ----------------------------------
        # Similarity
        # ----------------------------------

        similarity = calculate_similarity(
            answer,
            evidence
        )

        # ----------------------------------
        # Contradiction detection
        # ----------------------------------

        print("\nChecking evidence relationship...")

        contradiction = detect_contradiction(
            evidence,
            answer
        )

        # ----------------------------------
        # Temporary evaluation signals
        #
        # We use neutral values here because
        # this evaluation focuses on whether
        # the evidence relationship is correct.
        # ----------------------------------

        consistency = 1.0
        probability = 1.0

        # ----------------------------------
        # TPS
        # ----------------------------------

        tps = calculate_tps(
            similarity,
            consistency,
            probability,
            contradiction
        )

        decision = make_decision(
            tps
        )

        # ----------------------------------
        # Expected vs actual
        # ----------------------------------

        if expected == "SUPPORTED":

            supported_total += 1

            is_correct = (
                contradiction == "SUPPORTED"
            )

            if is_correct:
                supported_correct += 1

        elif expected == "CONTRADICTED":

            contradicted_total += 1

            is_correct = (
                contradiction == "CONTRADICTED"
            )

            if is_correct:
                contradicted_correct += 1

        elif expected == "INSUFFICIENT":

            insufficient_total += 1

            is_correct = (
                contradiction == "UNCERTAIN"
            )

            if is_correct:
                insufficient_correct += 1

        else:

            is_correct = False

        if is_correct:
            correct += 1

        # ----------------------------------
        # Display
        # ----------------------------------

        print("\nVerification:")
        print(
            f"Semantic Similarity : "
            f"{similarity:.4f}"
        )

        print(
            f"Evidence Relation   : "
            f"{contradiction}"
        )

        print(
            f"TPS                 : "
            f"{tps * 100:.2f}%"
        )

        print(
            f"Decision            : "
            f"{decision}"
        )

        if is_correct:

            print("Evaluation          : CORRECT")

        else:

            print("Evaluation          : INCORRECT")

    # ======================================
    # Final statistics
    # ======================================

    accuracy = (
        correct / total * 100
        if total > 0
        else 0
    )

    print("\n================================")
    print("FINAL EVALUATION RESULTS")
    print("================================")

    print(
        f"\nTotal test cases : {total}"
    )

    print(
        f"Correct cases    : {correct}"
    )

    print(
        f"Incorrect cases  : {total - correct}"
    )

    print(
        f"Overall accuracy : {accuracy:.2f}%"
    )

    print("\nCategory Performance")
    print("--------------------")

    if supported_total > 0:

        print(
            f"SUPPORTED    : "
            f"{supported_correct}/{supported_total}"
        )

    if contradicted_total > 0:

        print(
            f"CONTRADICTED : "
            f"{contradicted_correct}/{contradicted_total}"
        )

    if insufficient_total > 0:

        print(
            f"INSUFFICIENT : "
            f"{insufficient_correct}/{insufficient_total}"
        )

    print("\n================================")
    print("EVALUATION COMPLETE")
    print("================================")