import re
import ollama


# ==========================================
# Basic text normalization
# ==========================================

def normalize(text):
    text = text.lower()
    text = re.sub(r"[^a-z0-9\s]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


# ==========================================
# Detect obvious contradiction patterns
# ==========================================

def rule_based_check(evidence, answer):

    evidence_lower = normalize(evidence)
    answer_lower = normalize(answer)

    # --------------------------------------
    # Rule 1: labeled vs unlabeled
    # --------------------------------------

    if "labeled" in evidence_lower and "unlabeled" in answer_lower:
        return "CONTRADICTED"

    if "unlabeled" in evidence_lower and "labeled" in answer_lower:
        return "CONTRADICTED"

    # --------------------------------------
    # Rule 2: explicit negation
    # --------------------------------------

    if "does not" in answer_lower:
        positive_phrase = answer_lower.replace(
            "does not", ""
        ).strip()

        if positive_phrase in evidence_lower:
            return "CONTRADICTED"

    # --------------------------------------
    # Rule 3: strong unsupported claims
    # --------------------------------------

    strong_words = [
        "always",
        "never",
        "exactly",
        "guaranteed",
        "99%",
        "one million",
        "100%"
    ]

    contains_strong_claim = any(
        word in answer_lower
        for word in strong_words
    )

    if contains_strong_claim:

        # If the exact strong claim is not present
        # in the evidence, don't allow the answer
        # to be automatically marked supported.

        if not all(
            word in evidence_lower
            for word in strong_words
            if word in answer_lower
        ):
            return "UNCERTAIN"

    # --------------------------------------
    # Rule 4: Exact / near-exact support
    # --------------------------------------

    if evidence_lower == answer_lower:
        return "SUPPORTED"

    return None


# ==========================================
# LLM Evidence Classification
# ==========================================

def llm_check(evidence, answer):

    prompt = f"""
You are an evidence verification system.

Compare the ANSWER against the EVIDENCE.

EVIDENCE:
{evidence}

ANSWER:
{answer}

Choose exactly one:

SUPPORTED
CONTRADICTED
UNCERTAIN

Rules:

SUPPORTED:
The evidence directly establishes the main claim
in the answer.

CONTRADICTED:
The evidence directly conflicts with the main claim
in the answer.

UNCERTAIN:
The evidence does not establish the claim and does
not directly contradict it.

Important:

Missing evidence is NOT contradiction.

Missing evidence is NOT support.

Return ONLY one word:

SUPPORTED
CONTRADICTED
UNCERTAIN
"""

    response = ollama.chat(
        model="llama3:8b",
        messages=[
            {
                "role": "user",
                "content": prompt
            }
        ],
        options={
            "temperature": 0
        }
    )

    result = (
        response["message"]["content"]
        .strip()
        .upper()
    )

    print("\nLLM classification:")
    print(result)

    lines = [
        line.strip().upper()
        for line in result.splitlines()
        if line.strip()
    ]

    # Check exact labels from bottom to top.

    for line in reversed(lines):

        if line == "SUPPORTED":
            return "SUPPORTED"

        if line == "CONTRADICTED":
            return "CONTRADICTED"

        if line == "UNCERTAIN":
            return "UNCERTAIN"

        if line == "UNCERTAINED":
            return "UNCERTAIN"

    # Explicit formats

    if "CLASSIFICATION: CONTRADICTED" in result:
        return "CONTRADICTED"

    if "CLASSIFICATION: SUPPORTED" in result:
        return "SUPPORTED"

    if "CLASSIFICATION: UNCERTAIN" in result:
        return "UNCERTAIN"

    if "CLASSIFICATION: UNCERTAINED" in result:
        return "UNCERTAIN"

    return "UNCERTAIN"


# ==========================================
# Main contradiction detector
# ==========================================

def detect_contradiction(evidence, answer):

    # First use deterministic rules.

    rule_result = rule_based_check(
        evidence,
        answer
    )

    if rule_result is not None:

        print("\nRule-based classification:")
        print(rule_result)

        return rule_result

    # If rules cannot decide,
    # use Llama.

    return llm_check(
        evidence,
        answer
    )


# ==========================================
# Manual Test
# ==========================================

if __name__ == "__main__":

    print("================================")
    print("TRUTHGUARD HYBRID VERIFIER")
    print("================================")

    evidence = input(
        "\nEnter evidence: "
    )

    answer = input(
        "\nEnter answer: "
    )

    result = detect_contradiction(
        evidence,
        answer
    )

    print("\n================================")
    print("RESULT")
    print("================================")

    print(
        f"Evidence Relation : {result}"
    )