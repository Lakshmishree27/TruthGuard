import re

from transformers import pipeline


# ============================================================
# LOAD NLI MODEL
# ============================================================

print("Loading TruthGuard Hybrid V2 Verifier...")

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
# NLI ANALYSIS
# ============================================================

def analyze_nli(evidence, answer):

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
# HYBRID V2 DECISION
# ============================================================

def hybrid_verify(evidence, answer):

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

    # ========================================================
    # RULE 1
    # Strong unsupported claim
    #
    # If the answer contains an absolute/quantitative claim
    # and BART sees the relationship as neutral,
    # classify it as INSUFFICIENT.
    # ========================================================

    if (
        strong_claim == 1
        and neutral > entailment
        and neutral > contradiction
    ):

        relation = "INSUFFICIENT"

    # ========================================================
    # RULE 2
    # BART contradiction
    # ========================================================

    elif (
        contradiction > entailment
        and contradiction > neutral
    ):

        relation = "CONTRADICTED"

    # ========================================================
    # RULE 3
    # BART entailment
    # ========================================================

    elif (
        entailment > contradiction
        and entailment > neutral
    ):

        relation = "SUPPORTED"

    # ========================================================
    # RULE 4
    # Neutral evidence
    # ========================================================

    else:

        relation = "INSUFFICIENT"

    return {
        "relation": relation,
        "entailment": entailment,
        "contradiction": contradiction,
        "neutral": neutral,
        "strong_claim": strong_claim,
        "negation": negation
    }


# ============================================================
# MANUAL TEST
# ============================================================

if __name__ == "__main__":

    print("\n================================")
    print("TRUTHGUARD HYBRID V2 VERIFIER")
    print("================================")

    evidence = input(
        "\nEnter evidence: "
    )

    answer = input(
        "\nEnter answer: "
    )

    print(
        "\nAnalyzing evidence-answer relationship..."
    )

    result = hybrid_verify(
        evidence,
        answer
    )

    print("\n================================")
    print("HYBRID V2 VERIFICATION RESULT")
    print("================================")

    print(
        f"\nEvidence Relation : "
        f"{result['relation']}"
    )

    print(
        f"\nEntailment       : "
        f"{result['entailment'] * 100:.2f}%"
    )

    print(
        f"Contradiction    : "
        f"{result['contradiction'] * 100:.2f}%"
    )

    print(
        f"Neutral          : "
        f"{result['neutral'] * 100:.2f}%"
    )

    print(
        f"\nStrong Claim     : "
        f"{result['strong_claim']}"
    )

    print(
        f"Negation         : "
        f"{result['negation']}"
    )