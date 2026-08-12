import re

from transformers import pipeline


# ============================================================
# LOAD NLI MODEL
# ============================================================

print("Loading TruthGuard Hybrid V5 Verifier...")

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
# EXPLICIT NEGATION CONTRADICTION
# ============================================================

def detect_negation_contradiction(
    evidence,
    answer
):

    evidence_text = normalize(evidence)
    answer_text = normalize(answer)

    # --------------------------------------------------------
    # Pattern:
    #
    # Evidence:
    # X does something.
    #
    # Answer:
    # X never does something.
    # --------------------------------------------------------

    if "never" in answer_text:

        answer_without_never = answer_text.replace(
            "never",
            ""
        )

        answer_without_never = re.sub(
            r"\s+",
            " ",
            answer_without_never
        ).strip()

        # If the remaining core statement is very similar
        # to the evidence, the answer directly negates it.

        evidence_words = set(
            evidence_text.split()
        )

        answer_words = set(
            answer_without_never.split()
        )

        if len(answer_words) > 0:

            overlap = (
                len(
                    evidence_words.intersection(
                        answer_words
                    )
                )
                /
                len(answer_words)
            )

            if overlap >= 0.60:

                return 1

    # --------------------------------------------------------
    # "does not" contradiction
    # --------------------------------------------------------

    negation_patterns = [
        "does not",
        "do not",
        "did not",
        "cannot",
        "can't",
        "doesn't",
        "don't"
    ]

    for pattern in negation_patterns:

        if pattern in answer_text:

            answer_without_negation = (
                answer_text.replace(
                    pattern,
                    ""
                )
            )

            answer_without_negation = re.sub(
                r"\s+",
                " ",
                answer_without_negation
            ).strip()

            evidence_words = set(
                evidence_text.split()
            )

            answer_words = set(
                answer_without_negation.split()
            )

            if len(answer_words) > 0:

                overlap = (
                    len(
                        evidence_words.intersection(
                            answer_words
                        )
                    )
                    /
                    len(answer_words)
                )

                if overlap >= 0.60:

                    return 1

    return 0


# ============================================================
# DIRECT CONTRADICTION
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
    # DNS
    # --------------------------------------------------------

    if (
        "ip addresses" in evidence_text
        and "physical addresses" in answer_text
    ):
        return 1

    if (
        "physical addresses" in evidence_text
        and "ip addresses" in answer_text
    ):
        return 1

    # --------------------------------------------------------
    # Stack ordering
    # --------------------------------------------------------

    if (
        "last in first out" in evidence_text
        and "first in first out" in answer_text
    ):
        return 1

    if (
        "first in first out" in evidence_text
        and "last in first out" in answer_text
    ):
        return 1

    # --------------------------------------------------------
    # Ordered vs unordered
    # --------------------------------------------------------

    if (
        "ordered" in evidence_text
        and "unordered" in answer_text
    ):
        return 1

    if (
        "unordered" in evidence_text
        and "ordered" in answer_text
    ):
        return 1

    # --------------------------------------------------------
    # Reliable vs unreliable
    # --------------------------------------------------------

    if (
        "reliable" in evidence_text
        and "unreliable" in answer_text
    ):
        return 1

    if (
        "unreliable" in evidence_text
        and "reliable" in answer_text
    ):
        return 1

    # --------------------------------------------------------
    # Connected vs connectionless
    # --------------------------------------------------------

    if (
        "connected" in evidence_text
        and "connectionless" in answer_text
    ):
        return 1

    if (
        "connectionless" in evidence_text
        and "connected" in answer_text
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
# HYBRID V5 DECISION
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

    negation_conflict = detect_negation_contradiction(
        evidence,
        answer
    )

    # ========================================================
    # RULE 1
    # DIRECT CONTRADICTION
    # ========================================================

    if direct_conflict == 1:

        relation = "CONTRADICTED"

    # ========================================================
    # RULE 2
    # EXPLICIT NEGATION OF EVIDENCE
    # ========================================================

    elif negation_conflict == 1:

        relation = "CONTRADICTED"

    # ========================================================
    # RULE 3
    # STRONG UNSUPPORTED CLAIM
    # ========================================================

    elif strong_claim == 1:

        relation = "INSUFFICIENT"

    # ========================================================
    # RULE 4
    # STRONG ENTAILMENT
    # ========================================================

    elif (
        entailment >= 0.70
        and entailment > contradiction
    ):

        relation = "SUPPORTED"

    # ========================================================
    # RULE 5
    # VERY STRONG CONTRADICTION
    # ========================================================

    elif (
        contradiction >= 0.90
        and contradiction > entailment
    ):

        relation = "CONTRADICTED"

    # ========================================================
    # RULE 6
    # VERY STRONG ENTAILMENT
    # ========================================================

    elif entailment >= 0.90:

        relation = "SUPPORTED"

    # ========================================================
    # RULE 7
    # DEFAULT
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
        "direct_conflict": direct_conflict,
        "negation_conflict": negation_conflict
    }


# ============================================================
# MANUAL TEST
# ============================================================

if __name__ == "__main__":

    print("\n================================")
    print("TRUTHGUARD HYBRID V5 VERIFIER")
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
    print("HYBRID V5 VERIFICATION RESULT")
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

    print(
        f"Negation Conflict: "
        f"{result['negation_conflict']}"
    )