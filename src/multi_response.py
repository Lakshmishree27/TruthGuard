# ============================================================
# TRUTHGUARD - MULTIPLE RESPONSE GENERATOR
# ============================================================

import ollama


# ============================================================
# CONFIGURATION
# ============================================================

MODEL_NAME = "llama3:8b"

DEFAULT_NUM_RESPONSES = 3


# ============================================================
# GENERATE MULTIPLE RESPONSES
# ============================================================

def generate_multiple_responses(
    question,
    evidence,
    num_responses=DEFAULT_NUM_RESPONSES
):
    """
    Generate multiple independent answers for the same question.

    The model is instructed to use ONLY the supplied evidence.
    """

    if not question:
        return []

    if not evidence:
        return []

    responses = []

    # --------------------------------------------------------
    # BUILD EVIDENCE
    # --------------------------------------------------------

    evidence_text = []

    for index, item in enumerate(
        evidence,
        start=1
    ):

        source = item.get(
            "source",
            "Unknown"
        )

        text = item.get(
            "text",
            ""
        )

        if not text:
            continue

        evidence_text.append(
            f"""
EVIDENCE {index}

SOURCE:
{source}

TEXT:
{text}
"""
        )

    evidence_block = "\n".join(
        evidence_text
    )

    # --------------------------------------------------------
    # GENERATE RESPONSES
    # --------------------------------------------------------

    print()
    print(
        "Generating multiple independent responses..."
    )

    for index in range(
        num_responses
    ):

        print(
            f"Generating response "
            f"{index + 1}/{num_responses}..."
        )

        prompt = f"""
You are TruthGuard AI.

Answer the question using ONLY the evidence supplied below.

Rules:

1. Use only information explicitly present in the evidence.
2. Do not use outside knowledge.
3. Do not guess.
4. Do not invent facts.
5. Keep the answer concise.
6. Every factual statement must be supported by the evidence.
7. If the evidence is insufficient, clearly say so.

QUESTION:

{question}

EVIDENCE:

{evidence_block}

FINAL ANSWER:
"""

        try:

            response = ollama.chat(
                model=MODEL_NAME,
                messages=[
                    {
                        "role": "system",
                        "content": (
                            "You are TruthGuard, an "
                            "evidence-grounded verification system."
                        )
                    },
                    {
                        "role": "user",
                        "content": prompt
                    }
                ]
            )

            answer = (
                response
                .get("message", {})
                .get("content", "")
                .strip()
            )

            if answer:

                responses.append(
                    answer
                )

        except Exception as error:

            print(
                "Response generation error:",
                error
            )

    print(
        "Generated responses:",
        len(responses)
    )

    return responses


# ============================================================
# PRINT RESPONSES
# ============================================================

def print_multiple_responses(
    responses
):

    print()
    print(
        "=========================================="
    )

    print(
        "TRUTHGUARD MULTIPLE RESPONSES"
    )

    print(
        "=========================================="
    )

    for index, response in enumerate(
        responses,
        start=1
    ):

        print()
        print(
            f"Response {index}:"
        )

        print(
            response
        )


# ============================================================
# DIRECT TEST
# ============================================================

if __name__ == "__main__":

    question = input(
        "\nEnter question: "
    )

    test_evidence = [

        {
            "source":
                "Prime Minister's Office, "
                "Government of India",

            "text":
                "Narendra Modi is the Prime Minister "
                "of India."
        }
    ]

    responses = generate_multiple_responses(
        question,
        test_evidence,
        num_responses=3
    )

    print_multiple_responses(
        responses
    )