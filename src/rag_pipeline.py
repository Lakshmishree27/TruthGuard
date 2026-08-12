import ollama

from retriever import retrieve_evidence
from truthguard_engine import verify


# ============================================================
# TRUTHGUARD END-TO-END BACKEND
# ============================================================


# ============================================================
# 1. GENERATE ANSWER
# ============================================================

def generate_answer(question, evidence):

    evidence_text = "\n\n".join(
        item["text"]
        for item in evidence
    )

    prompt = f"""
You are TruthGuard AI.

Answer the question using ONLY the evidence provided below.

Do not invent information.
Do not use outside knowledge.

If the evidence does not contain enough information,
say that the evidence is insufficient.

EVIDENCE:
{evidence_text}

QUESTION:
{question}

Give a concise answer.
"""

    response = ollama.chat(
        model="llama3:8b",
        messages=[
            {
                "role": "user",
                "content": prompt
            }
        ]
    )

    return response["message"]["content"]


# ============================================================
# 2. COMPLETE TRUTHGUARD QUERY
# ============================================================

def truthguard_query(question):

    print("\nRetrieving evidence...")

    # --------------------------------------------------------
    # Retrieve source-aware evidence
    # --------------------------------------------------------

    evidence = retrieve_evidence(
        question,
        top_k=3
    )

    # --------------------------------------------------------
    # Generate answer
    # --------------------------------------------------------

    print("Generating answer...")

    answer = generate_answer(
        question,
        evidence
    )

    # --------------------------------------------------------
    # Combine retrieved evidence
    # --------------------------------------------------------

    evidence_text = "\n\n".join(
        item["text"]
        for item in evidence
    )

    # --------------------------------------------------------
    # Verify generated answer
    # --------------------------------------------------------

    print("Running TruthGuard verification...")

    verification = verify(
        evidence_text,
        answer
    )

    # --------------------------------------------------------
    # Return complete structured result
    # --------------------------------------------------------

    return {
        "question": question,
        "answer": answer,
        "evidence": evidence,
        "verification": verification
    }


# ============================================================
# 3. TERMINAL TEST
# ============================================================

if __name__ == "__main__":

    print()
    print("==========================================")
    print("       TRUTHGUARD END-TO-END BACKEND")
    print("==========================================")

    question = input(
        "\nEnter your question: "
    )

    result = truthguard_query(
        question
    )

    # ========================================================
    # QUESTION
    # ========================================================

    print("\n==========================================")
    print("QUESTION")
    print("==========================================")

    print(
        result["question"]
    )


    # ========================================================
    # ANSWER
    # ========================================================

    print("\n==========================================")
    print("TRUTHGUARD ANSWER")
    print("==========================================")

    print(
        result["answer"]
    )


    # ========================================================
    # EVIDENCE
    # ========================================================

    print("\n==========================================")
    print("RETRIEVED EVIDENCE")
    print("==========================================")

    for i, item in enumerate(
        result["evidence"],
        start=1
    ):

        print(f"\nEvidence {i}")
        print("------------------------------")

        print(
            f"Text       : {item['text']}"
        )

        print(
            f"Source     : {item['source']}"
        )

        print(
            f"Document   : {item['document']}"
        )

        print(
            f"Relevance  : "
            f"{item['relevance'] * 100:.2f}%"
        )


    # ========================================================
    # VERIFICATION
    # ========================================================

    verification = result["verification"]

    print("\n==========================================")
    print("TRUTHGUARD VERIFICATION")
    print("==========================================")

    print(
        f"\nEvidence Relation : "
        f"{verification['relation']}"
    )

    print(
        f"Entailment       : "
        f"{verification['entailment'] * 100:.2f}%"
    )

    print(
        f"Contradiction    : "
        f"{verification['contradiction'] * 100:.2f}%"
    )

    print(
        f"Neutral          : "
        f"{verification['neutral'] * 100:.2f}%"
    )

    print(
        f"\nTruth Probability Score : "
        f"{verification['tps']:.2f}%"
    )

    print(
        f"Confidence              : "
        f"{verification['confidence']:.2f}%"
    )

    print(
        f"\nStrong Claim     : "
        f"{verification['strong_claim']}"
    )

    print(
        f"Negation         : "
        f"{verification['negation']}"
    )

    print(
        f"Direct Conflict  : "
        f"{verification['direct_conflict']}"
    )

    print(
        f"Negation Conflict: "
        f"{verification['negation_conflict']}"
    )

    print(
        f"\nExplanation: "
        f"{verification['explanation']}"
    )

    print("\n==========================================")