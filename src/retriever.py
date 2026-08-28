import chromadb
from sentence_transformers import SentenceTransformer


# ============================================================
# TRUTHGUARD RETRIEVER
# ============================================================

print("==========================================")
print("      TRUTHGUARD RETRIEVER")
print("==========================================")
print()


# ============================================================
# 1. LOAD EMBEDDING MODEL
# ============================================================

print("Loading embedding model...")

embedding_model = SentenceTransformer(
    "all-MiniLM-L6-v2"
)

print("Embedding model loaded.")


# ============================================================
# 2. CONNECT TO CHROMADB
# ============================================================

print("\nConnecting to ChromaDB...")

client = chromadb.PersistentClient(
    path="models/chroma_db"
)

collection = client.get_collection(
    name="truthguard_knowledge"
)

print(
    f"Collection loaded. "
    f"Documents: {collection.count()}"
)


# ============================================================
# 3. RETRIEVE EVIDENCE
# ============================================================

def retrieve_evidence(
    question,
    top_k=3,
    relevance_threshold=0.05
):

    # --------------------------------------------------------
    # Convert question into embedding
    # --------------------------------------------------------

    question_embedding = embedding_model.encode(
        question,
        normalize_embeddings=True
    ).tolist()


    # --------------------------------------------------------
    # Search ChromaDB
    # --------------------------------------------------------

    results = collection.query(
        query_embeddings=[
            question_embedding
        ],
        n_results=top_k,
        include=[
            "documents",
            "metadatas",
            "distances"
        ]
    )


    # --------------------------------------------------------
    # Extract results safely
    # --------------------------------------------------------

    documents = results.get(
        "documents",
        [[]]
    )[0]

    metadatas = results.get(
        "metadatas",
        [[]]
    )[0]

    distances = results.get(
        "distances",
        [[]]
    )[0]


    evidence = []


    # ========================================================
    # 4. CONVERT DISTANCE TO SIMILARITY
    # ========================================================

    for i, document in enumerate(documents):

        distance = distances[i]


        # ChromaDB uses L2 distance by default.
        #
        # Because our embeddings are normalized:
        #
        # L2 distance² = 2 - 2*cosine_similarity
        #
        # Therefore:
        #
        # cosine_similarity = 1 - (distance / 2)

        similarity = 1.0 - (
            distance / 2.0
        )


        # Keep similarity between 0 and 1

        similarity = max(
            0.0,
            min(
                1.0,
                float(similarity)
            )
        )


        # ----------------------------------------------------
        # Skip evidence below threshold
        # ----------------------------------------------------

        if similarity < relevance_threshold:
            continue


        # ----------------------------------------------------
        # Get metadata
        # ----------------------------------------------------

        metadata = {}

        if i < len(metadatas):

            metadata = (
                metadatas[i]
                or {}
            )


        # ----------------------------------------------------
        # Create evidence object
        # ----------------------------------------------------

        evidence.append({

            "text": document,

            "source": metadata.get(
                "source",
                "TruthGuard Knowledge Base"
            ),

            "source_type": metadata.get(
                "source_type",
                "LOCAL_KNOWLEDGE"
            ),

            "document": metadata.get(
                "document",
                "knowledge.txt"
            ),

            "chunk_id": metadata.get(
                "chunk_id",
                i
            ),

            "relevance": similarity
        })


    return evidence


# ============================================================
# 5. TEST RETRIEVER
# ============================================================

if __name__ == "__main__":

    print()
    print("==========================================")
    print("       TRUTHGUARD RETRIEVER TEST")
    print("==========================================")

    question = input(
        "\nEnter your question: "
    ).strip()


    if not question:

        print(
            "\nERROR: Question cannot be empty."
        )

        raise SystemExit


    # --------------------------------------------------------
    # Retrieve evidence
    # --------------------------------------------------------

    evidence = retrieve_evidence(
        question,
        top_k=3,
        relevance_threshold=0.05
    )


    # --------------------------------------------------------
    # Display results
    # --------------------------------------------------------

    print(
        "\n# Retrieved Evidence"
    )


    if not evidence:

        print(
            "\nNo sufficiently relevant evidence found."
        )


    else:

        for i, item in enumerate(
            evidence,
            start=1
        ):

            print()
            print(
                f"## Evidence {i}"
            )

            print(
                "\nText       : "
                +
                item["text"]
            )

            print(
                "Source     : "
                +
                item["source"]
            )

            print(
                "Source Type: "
                +
                item["source_type"]
            )

            print(
                "Document   : "
                +
                item["document"]
            )

            print(
                "Chunk ID   : "
                +
                str(item["chunk_id"])
            )

            print(
                "Relevance  : "
                +
                f"{item['relevance'] * 100:.2f}%"
            )


    print()
    print("==========================================")
    print("        RETRIEVER TEST COMPLETE")
    print("==========================================")