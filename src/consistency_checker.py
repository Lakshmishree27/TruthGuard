import re
from collections import Counter

import ollama
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity


# ============================================================
# TRUTHGUARD MULTI-GENERATION CONSISTENCY CHECKER
# ============================================================

MODEL_NAME = "llama3:8b"

print("Loading consistency similarity model...")

similarity_model = SentenceTransformer(
    "all-MiniLM-L6-v2"
)


# ============================================================
# 1. GENERATE MULTIPLE ANSWERS
# ============================================================

def generate_multiple_answers(
    question,
    evidence,
    num_answers=3
):

    evidence_text = ""

    for index, item in enumerate(
        evidence,
        start=1
    ):

        evidence_text += f"""
EVIDENCE {index}

SOURCE:
{item.get("source", "Unknown")}

TEXT:
{item.get("text", "")}

"""


    prompt = f"""
You are TruthGuard AI.

Answer the following question using ONLY the
provided evidence.

Do not use outside knowledge.
Do not guess.
Do not add unsupported facts.

QUESTION:

{question}

AVAILABLE EVIDENCE:

{evidence_text}

Give one concise factual answer.
"""


    answers = []


    for i in range(num_answers):

        print(
            f"Generating candidate answer "
            f"{i + 1}/{num_answers}..."
        )

        response = ollama.chat(

            model=MODEL_NAME,

            messages=[

                {
                    "role": "system",

                    "content":
                        "You are a strict "
                        "evidence-grounded "
                        "answering system."
                },

                {
                    "role": "user",
                    "content": prompt
                }

            ]
        )


        answer = response[
            "message"
        ][
            "content"
        ].strip()


        if answer:

            answers.append(
                answer
            )


    return answers


# ============================================================
# 2. NORMALIZE ANSWER
# ============================================================

def normalize_answer(text):

    text = str(
        text
    ).lower()

    text = re.sub(
        r"\s+",
        " ",
        text
    )

    text = re.sub(
        r"[^\w\s]",
        "",
        text
    )

    return text.strip()


# ============================================================
# 3. CALCULATE PAIRWISE SIMILARITY
# ============================================================

def calculate_pairwise_similarity(
    answers
):

    if len(answers) < 2:

        return 1.0


    embeddings = similarity_model.encode(
        answers
    )


    similarities = []


    for i in range(
        len(answers)
    ):

        for j in range(
            i + 1,
            len(answers)
        ):

            score = cosine_similarity(

                [embeddings[i]],

                [embeddings[j]]

            )[0][0]


            similarities.append(
                float(score)
            )


    if not similarities:

        return 1.0


    return max(
        0.0,
        min(
            1.0,
            sum(similarities)
            /
            len(similarities)
        )
    )


# ============================================================
# 4. DETECT EXACT AGREEMENT
# ============================================================

def calculate_exact_agreement(
    answers
):

    if not answers:

        return 0.0


    normalized = [
        normalize_answer(answer)
        for answer in answers
    ]


    counts = Counter(
        normalized
    )


    most_common_count = counts.most_common(
        1
    )[0][1]


    return (
        most_common_count
        /
        len(normalized)
    )


# ============================================================
# 5. FINAL CONSISTENCY SCORE
# ============================================================

def calculate_consistency_score(
    answers
):

    if not answers:

        return 0.0


    if len(answers) == 1:

        return 1.0


    semantic_score = (
        calculate_pairwise_similarity(
            answers
        )
    )


    exact_score = (
        calculate_exact_agreement(
            answers
        )
    )


    # Semantic similarity is more important
    # than exact wording agreement.

    consistency_score = (

        0.80 * semantic_score

        +

        0.20 * exact_score

    )


    return max(
        0.0,
        min(
            1.0,
            consistency_score
        )
    )


# ============================================================
# 6. COMPLETE CONSISTENCY ANALYSIS
# ============================================================

def analyze_consistency(
    question,
    evidence,
    num_answers=3
):

    print(
        "\n=========================================="
    )

    print(
        "TRUTHGUARD MULTI-GENERATION CONSISTENCY"
    )

    print(
        "=========================================="
    )


    answers = generate_multiple_answers(

        question,

        evidence,

        num_answers

    )


    print(
        f"\nGenerated answers: "
        f"{len(answers)}"
    )


    for index, answer in enumerate(
        answers,
        start=1
    ):

        print(
            f"\nCandidate Answer {index}:"
        )

        print(
            answer
        )


    score = (
        calculate_consistency_score(
            answers
        )
    )


    print(
        "\nConsistency Score: "
        f"{score * 100:.2f}%"
    )


    if score >= 0.80:

        verdict = "HIGH CONSISTENCY"

    elif score >= 0.60:

        verdict = "MODERATE CONSISTENCY"

    else:

        verdict = "LOW CONSISTENCY"


    print(
        "Consistency Verdict: "
        f"{verdict}"
    )


    return {

        "answers":
            answers,

        "consistency_score":
            score,

        "consistency_verdict":
            verdict

    }