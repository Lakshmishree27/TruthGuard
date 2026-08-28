# ============================================================
# TRUTHGUARD - SEMANTIC SIMILARITY
# ============================================================

from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity


# ============================================================
# MODEL
# ============================================================

MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"

print(
    "Loading TruthGuard semantic similarity model..."
)

model = SentenceTransformer(
    MODEL_NAME
)


# ============================================================
# EMBEDDING
# ============================================================

def create_embedding(text):
    """
    Convert text into a semantic embedding.
    """

    if not text:
        return None

    embedding = model.encode(
        [text],
        normalize_embeddings=True
    )

    return embedding


# ============================================================
# SEMANTIC SIMILARITY
# ============================================================

def calculate_semantic_similarity(
    text_a,
    text_b
):
    """
    Calculate cosine semantic similarity.

    Returns a value between 0 and 1.
    """

    if not text_a or not text_b:
        return 0.0

    embedding_a = create_embedding(
        text_a
    )

    embedding_b = create_embedding(
        text_b
    )

    if (
        embedding_a is None
        or
        embedding_b is None
    ):
        return 0.0

    score = cosine_similarity(
        embedding_a,
        embedding_b
    )[0][0]

    # Cosine similarity can theoretically
    # be negative. TruthGuard normalizes
    # the useful range to 0-1.

    score = max(
        0.0,
        min(
            1.0,
            float(score)
        )
    )

    return round(
        score,
        4
    )


# ============================================================
# MULTIPLE RESPONSE SIMILARITY
# ============================================================

def calculate_response_similarity(
    responses
):
    """
    Calculate average semantic similarity
    between multiple generated responses.
    """

    if not responses:
        return 0.0

    if len(responses) == 1:
        return 1.0

    scores = []

    for i in range(
        len(responses)
    ):

        for j in range(
            i + 1,
            len(responses)
        ):

            score = calculate_semantic_similarity(
                responses[i],
                responses[j]
            )

            scores.append(
                score
            )

            print(
                f"Semantic similarity "
                f"Response {i + 1} "
                f"vs Response {j + 1}: "
                f"{score:.4f}"
            )

    if not scores:
        return 0.0

    average = (
        sum(scores)
        /
        len(scores)
    )

    return round(
        average,
        4
    )


# ============================================================
# EVIDENCE VS ANSWER
# ============================================================

def calculate_evidence_answer_similarity(
    evidence,
    answer
):
    """
    Measure how semantically similar the
    generated answer is to the supplied evidence.
    """

    if not evidence or not answer:
        return 0.0

    return calculate_semantic_similarity(
        evidence,
        answer
    )


# ============================================================
# REPORT
# ============================================================

def print_similarity_report(
    responses
):

    print()
    print(
        "=========================================="
    )

    print(
        "TRUTHGUARD SEMANTIC SIMILARITY"
    )

    print(
        "=========================================="
    )

    score = calculate_response_similarity(
        responses
    )

    print()
    print(
        "Average Semantic Similarity : "
        f"{score:.4f}"
    )

    print(
        "Average Semantic Similarity : "
        f"{score * 100:.2f}%"
    )


# ============================================================
# DIRECT TEST
# ============================================================

if __name__ == "__main__":

    responses = [

        """
        Narendra Modi is the current
        Prime Minister of India.
        """,

        """
        The current Prime Minister
        of India is Narendra Modi.
        """,

        """
        Narendra Modi currently serves
        as India's Prime Minister.
        """
    ]

    print_similarity_report(
        responses
    )