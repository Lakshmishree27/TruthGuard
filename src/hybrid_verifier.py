import re

from transformers import pipeline


# ============================================================
# LOAD NLI MODEL
# ============================================================

print("Loading TruthGuard Hybrid Verifier...")

nli_classifier = pipeline(
    "text-classification",
    model="facebook/bart-large-mnli"
)


# ============================================================
# TEXT NORMALIZATION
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
# SIMPLE CONTRADICTION SIGNAL
# ============================================================

def detect_contradiction_signal(
    evidence,
    answer
):

    evidence_text = normalize(evidence)
    answer_text = normalize(answer)

    # --------------------------------------------------------
    # Labeled vs unlabeled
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
    # Common opposite pairs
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

        ("continuous", "categorical"),
        ("categorical", "continuous"),

        ("increases", "reduces"),
        ("reduces", "increases"),

        ("allows", "prevents"),
        ("prevents", "allows"),

        ("identifies", "does not identify"),
        ("does not identify", "identifies")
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
# HYBRID DECISION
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

    # ========================================================
    # RULE 1
    # Explicit contradiction signal
    # ========================================================

    if contradiction_signal == 1:

        if contradiction >= 0.20:

            final_relation = "CONTRADICTED"

        else:

            final_relation = "CONTRADICTED"

    # ========================================================
    # RULE 2
    # Strong unsupported claims
    #
    # If the answer makes an absolute/quantitative claim
    # and NLI sees neutrality, treat it as INSUFFICIENT.
    # ========================================================

    elif (
        strong_claim == 1
        and neutral > contradiction
        and neutral > entailment
    ):

        final_relation = "INSUFFICIENT"

    # ========================================================
    # RULE 3
    # Strong contradiction
    # ========================================================

    elif (
        contradiction > entailment
        and contradiction > neutral
    ):

        final_relation = "CONTRADICTED"

    # ========================================================
    # RULE 4
    # Strong entailment
    # ========================================================

    elif (
        entailment > contradiction
        and entailment > neutral
    ):

        final_relation = "SUPPORTED"

    # ========================================================
    # RULE 5
    # Neutral evidence
    # ========================================================

    else:

        final_relation = "INSUFFICIENT"

    return {
        "relation": final_relation,
        "entailment": entailment,
        "contradiction": contradiction,
        "neutral": neutral,
        "strong_claim": strong_claim,
        "negation": negation,
        "contradiction_signal": contradiction_signal
    }


# ============================================================
# MANUAL TEST
# ============================================================

if __name__ == "__main__":

    print("\n================================")
    print("TRUTHGUARD HYBRID VERIFIER")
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
    print("HYBRID VERIFICATION RESULT")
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

    print(
        f"Contradiction Signal : "
        f"{result['contradiction_signal']}"
    )