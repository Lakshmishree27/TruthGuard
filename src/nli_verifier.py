from transformers import pipeline


# ============================================================
# TRUTHGUARD NLI VERIFIER
# ============================================================

print("Loading NLI model...")

classifier = pipeline(
    "text-classification",
    model="facebook/bart-large-mnli"
)


# ============================================================
# NLI CLASSIFICATION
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
    # TruthGuard mapping
    # --------------------------------------------------------

    if contradiction >= entailment and contradiction >= neutral:

        relationship = "CONTRADICTED"

    elif entailment >= contradiction and entailment >= neutral:

        relationship = "SUPPORTED"

    else:

        relationship = "INSUFFICIENT"


    return (
        relationship,
        entailment,
        contradiction,
        neutral
    )


# ============================================================
# MANUAL TEST
# ============================================================

if __name__ == "__main__":

    print("\n================================")
    print("TRUTHGUARD NLI VERIFIER")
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


    relationship, entailment, contradiction, neutral = (
        verify_relationship(
            evidence,
            answer
        )
    )


    print("\n================================")
    print("NLI VERIFICATION RESULT")
    print("================================")


    print(
        f"\nEvidence Relation : {relationship}"
    )


    print(
        f"\nEntailment       : "
        f"{entailment * 100:.2f}%"
    )


    print(
        f"Contradiction    : "
        f"{contradiction * 100:.2f}%"
    )


    print(
        f"Neutral          : "
        f"{neutral * 100:.2f}%"
    )