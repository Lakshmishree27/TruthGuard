import math

import ollama
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity


# ==========================================
# Load embedding model
# ==========================================

embedding_model = SentenceTransformer(
    "all-MiniLM-L6-v2"
)


# ==========================================
# Semantic similarity
# ==========================================

def calculate_similarity(answer, evidence):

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
# Self-consistency
# ==========================================

def calculate_consistency(answer):

    prompt = f"""
Rewrite the following answer in one short sentence
without changing its meaning.

Answer:
{answer}

Return only the rewritten sentence.
"""

    answers = []

    for _ in range(2):

        response = ollama.chat(
            model="llama3:8b",
            messages=[
                {
                    "role": "user",
                    "content": prompt
                }
            ]
        )

        answers.append(
            response["message"]["content"].strip()
        )

    embeddings = embedding_model.encode(
        answers
    )

    score = cosine_similarity(
        [embeddings[0]],
        [embeddings[1]]
    )[0][0]

    return max(
        0.0,
        min(1.0, float(score))
    )


# ==========================================
# Token probability
# ==========================================

def calculate_token_probability(answer):

    response = ollama.chat(
        model="llama3:8b",
        messages=[
            {
                "role": "user",
                "content": (
                    "Repeat the following answer exactly. "
                    "Do not add anything:\n\n"
                    + answer
                )
            }
        ],
        logprobs=True
    )

    logprobs = response["logprobs"]

    if not logprobs:
        return 0.0

    average_logprob = sum(
        item.logprob
        for item in logprobs
    ) / len(logprobs)

    probability = math.exp(
        average_logprob
    )

    return max(
        0.0,
        min(1.0, probability)
    )


# ==========================================
# Contradiction detection
# ==========================================

def detect_contradiction(
    evidence,
    answer
):

    prompt = f"""
You are a strict factual claim verification system.

You must compare ONLY the answer's factual claims
against the evidence.

EVIDENCE:
{evidence}

ANSWER:
{answer}

Classify the answer using exactly one of:

SUPPORTED
CONTRADICTED
UNCERTAIN

Use these rules very strictly.

SUPPORTED:
The evidence explicitly supports the factual claim
made by the answer.

CONTRADICTED:
The evidence explicitly states something that conflicts
with the factual claim made by the answer.

UNCERTAIN:
The answer contains a claim that is not established
by the evidence and is not explicitly contradicted.

IMPORTANT:

Do not assume facts that are not present in the evidence.

Do not use your general knowledge.

Do not treat topic similarity as factual support.

Missing evidence = UNCERTAIN.

Example 1:

Evidence:
Supervised learning uses labeled training data.

Answer:
Supervised learning uses labeled training data.

Classification:
SUPPORTED

Example 2:

Evidence:
Supervised learning uses labeled training data.

Answer:
Supervised learning uses completely unlabeled training data.

Classification:
CONTRADICTED

Example 3:

Evidence:
Supervised learning uses labeled training data.

Answer:
Supervised learning always achieves 99% accuracy.

Classification:
UNCERTAIN

Return your result in exactly this format:

LABEL: SUPPORTED
REASON: short explanation

OR

LABEL: CONTRADICTED
REASON: short explanation

OR

LABEL: UNCERTAIN
REASON: short explanation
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

    result = (
        response["message"]["content"]
        .strip()
        .upper()
    )

    print("\nContradiction analysis:")
    print(result)

    # Check UNCERTAIN first because the word
    # "SUPPORTED" or "CONTRADICTED" could appear
    # inside the explanation.
    if "LABEL: UNCERTAIN" in result:
        return "UNCERTAIN"

    if "LABEL: CONTRADICTED" in result:
        return "CONTRADICTED"

    if "LABEL: SUPPORTED" in result:
        return "SUPPORTED"

    # If the model does not follow the format,
    # fail safely as UNCERTAIN.
    return "UNCERTAIN"


# ==========================================
# Truth Probability Score
# ==========================================

def calculate_tps(
    similarity,
    consistency,
    probability,
    contradiction
):

    base_score = (
        similarity * 0.40
        + consistency * 0.35
        + probability * 0.25
    )

    if contradiction == "CONTRADICTED":

        penalty = 0.50

    elif contradiction == "UNCERTAIN":

        penalty = 0.15

    else:

        penalty = 0.0

    tps = base_score - penalty

    return max(
        0.0,
        min(1.0, tps)
    )


# ==========================================
# Decision engine
# ==========================================

def make_decision(tps):

    if tps >= 0.80:

        return "VERIFIED"

    elif tps >= 0.60:

        return "WARNING"

    else:

        return "REJECT"


# ==========================================
# Verify existing answer
# ==========================================

def verify_answer(
    question,
    evidence,
    answer
):

    print("\nCalculating semantic similarity...")

    similarity = calculate_similarity(
        answer,
        evidence
    )

    print("Calculating self-consistency...")

    consistency = calculate_consistency(
        answer
    )

    print("Calculating token probability...")

    probability = calculate_token_probability(
        answer
    )

    print("Checking contradiction...")

    contradiction = detect_contradiction(
        evidence,
        answer
    )

    tps = calculate_tps(
        similarity,
        consistency,
        probability,
        contradiction
    )

    decision = make_decision(
        tps
    )

    return {
        "question": question,
        "evidence": evidence,
        "answer": answer,
        "semantic_similarity": similarity,
        "self_consistency": consistency,
        "token_probability": probability,
        "contradiction": contradiction,
        "tps": tps,
        "decision": decision
    }


# ==========================================
# Main program
# ==========================================

if __name__ == "__main__":

    print("================================")
    print("       TRUTHGUARD VERIFIER")
    print("================================")

    question = input(
        "\nEnter your question: "
    )

    evidence = input(
        "\nEnter evidence: "
    )

    answer = input(
        "\nEnter answer to verify: "
    )

    result = verify_answer(
        question,
        evidence,
        answer
    )

    print("\n================================")
    print("       TRUTHGUARD RESULT")
    print("================================")

    print("\nAnswer being verified:")
    print(result["answer"])

    print(
        f"\nSemantic Similarity : "
        f"{result['semantic_similarity']:.4f}"
    )

    print(
        f"Self-Consistency    : "
        f"{result['self_consistency']:.4f}"
    )

    print(
        f"Token Probability   : "
        f"{result['token_probability']:.4f}"
    )

    print(
        f"Contradiction       : "
        f"{result['contradiction']}"
    )

    print(
        f"Truth Probability   : "
        f"{result['tps'] * 100:.2f}%"
    )

    print(
        f"Final Decision      : "
        f"{result['decision']}"
    )