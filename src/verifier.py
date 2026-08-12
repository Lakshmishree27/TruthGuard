from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity


# Load the embedding model
embedding_model = SentenceTransformer("all-MiniLM-L6-v2")


def calculate_semantic_similarity(answer, evidence):
    """
    Compare the meaning of the generated answer
    with the retrieved evidence.

    Returns a score between 0 and 1.
    """

    answer_embedding = embedding_model.encode([answer])
    evidence_embedding = embedding_model.encode([evidence])

    similarity = cosine_similarity(
        answer_embedding,
        evidence_embedding
    )[0][0]

    # Make sure the score stays between 0 and 1
    score = max(0.0, min(1.0, float(similarity)))

    return score


if __name__ == "__main__":

    evidence = """
    Supervised learning uses labeled training data.
    Common supervised learning tasks include classification
    and regression.
    """

    answer = """
Supervised learning works with completely unlabeled data
and does not use target labels.
"""

    score = calculate_semantic_similarity(
        answer,
        evidence
    )

    print("Semantic Similarity Score:")
    print("==========================")
    print(f"{score:.4f}")