import re

from transformers import pipeline


# ============================================================
# LOAD NLI MODEL
# ============================================================

print("Loading TruthGuard Hybrid V3 Verifier...")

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
# DIRECT CONTRADICTION DETECTION
# ============================================================

def detect_direct_contradiction(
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
    # Common direct opposites
    # --------------------------------------------------------

    opposite_pairs = [

        ("ip addresses", "physical addresses"),

        ("labeled", "unlabeled"),

        ("plaintext", "ciphertext"),

        ("first in first out", "last in first out"),

        ("last in first out", "first in first out"),

        ("reliable", "unreliable"),

        ("ordered", "unordered"),

        ("connected", "connectionless"),

        ("increases", "decreases"),

        ("increases", "reduces"),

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
# HYBRID V3 DECISION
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

    direct_conflict = detect_direct_contradiction(
        evidence,
        answer
    )

    # ========================================================
    # RULE 1
    # Strong direct contradiction
    # ========================================================

    if (
        direct_conflict == 1
        and contradiction >= 0.20
    ):

        relation = "CONTRADICTED"

    # ========================================================
    # RULE 2
    # Strong entailment
    # ========================================================

    elif (
        entailment >= 0.70
        and entailment > contradiction
    ):

        relation = "SUPPORTED"

    # ========================================================
    # RULE 3
    # Strong claim + neutral evidence
    # ========================================================

    elif (
        strong_claim == 1
        and neutral >= 0.50
    ):

        relation = "INSUFFICIENT"

    # ========================================================
    # RULE 4
    # Strong NLI contradiction
    #
    # Only use this when contradiction is very strong.
    # ========================================================

    elif (
        contradiction >= 0.90
        and contradiction > entailment
    ):

        relation = "CONTRADICTED"

    # ========================================================
    # RULE 5
    # Strong entailment fallback
    # ========================================================

    elif (
        entailment >= 0.90
    ):

        relation = "SUPPORTED"

    # ========================================================
    # RULE 6
    # Everything else is insufficient
    # ========================================================

    else:

        relation = "INSUFFICIENT"

    return {
        "relation": relation,
        "entailment": entailment,
        "contradiction": contradiction,
        "neutral": neutral,
        "strong_claim": strong_claim,
        "negation": negation,
        "direct_conflict": direct_conflict
    }


# ============================================================
# MANUAL TEST
# ============================================================

if __name__ == "__main__":

    print("\n================================")
    print("TRUTHGUARD HYBRID V3 VERIFIER")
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
    print("HYBRID V3 VERIFICATION RESULT")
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
        f"Direct Conflict  : "
        f"{result['direct_conflict']}"
    )