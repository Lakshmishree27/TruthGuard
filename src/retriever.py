import chromadb
from sentence_transformers import SentenceTransformer


# ============================================================
# TRUTHGUARD SOURCE-AWARE RETRIEVER
# ============================================================

print("Loading TruthGuard retriever...")

embedding_model = SentenceTransformer(
    "all-MiniLM-L6-v2"
)

client = chromadb.PersistentClient(
    path="models/chroma_db"
)

collection = client.get_collection(
    name="truthguard_knowledge"
)


# ============================================================
# RETRIEVE EVIDENCE
# ============================================================

def retrieve_evidence(question, top_k=3):

    question_embedding = embedding_model.encode(
        question
    ).tolist()

    results = collection.query(
        query_embeddings=[question_embedding],
        n_results=top_k,
        include=[
            "documents",
            "metadatas",
            "distances"
        ]
    )

    documents = results["documents"][0]
    metadatas = results["metadatas"][0]
    distances = results["distances"][0]

    evidence = []

    for document, metadata, distance in zip(
        documents,
        metadatas,
        distances
    ):

        # Chroma distance is converted into a simple
        # similarity-style score for display.
        relevance = max(
            0.0,
            1.0 - float(distance)
        )

        evidence.append({
            "text": document,
            "source": metadata.get(
                "source",
                "Unknown"
            ),
            "source_type": metadata.get(
                "source_type",
                "unknown"
            ),
            "document": metadata.get(
                "document",
                "Unknown"
            ),
            "chunk_id": metadata.get(
                "chunk_id",
                -1
            ),
            "relevance": relevance
        })

    return evidence


# ============================================================
# TEST RETRIEVER
# ============================================================

if __name__ == "__main__":

    print()
    print("==========================================")
    print("       TRUTHGUARD EVIDENCE RETRIEVER")
    print("==========================================")

    question = input(
        "\nEnter your question: "
    )

    evidence = retrieve_evidence(
        question,
        top_k=3
    )

    print("\nRetrieved Evidence:")
    print("===================")

    for i, item in enumerate(
        evidence,
        start=1
    ):

        print(f"\nEvidence {i}:")
        print("-------------------")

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
            f"Chunk ID    : {item['chunk_id']}"
        )

        print(
            f"Relevance  : "
            f"{item['relevance'] * 100:.2f}%"
        )