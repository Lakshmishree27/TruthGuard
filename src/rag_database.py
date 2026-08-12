import chromadb
from sentence_transformers import SentenceTransformer


print("==========================================")
print("   TRUTHGUARD KNOWLEDGE DATABASE BUILDER")
print("==========================================")
print()


# ============================================================
# 1. LOAD KNOWLEDGE DOCUMENT
# ============================================================

knowledge_path = "data/knowledge.txt"

print(f"Loading knowledge from: {knowledge_path}")

with open(
    knowledge_path,
    "r",
    encoding="utf-8"
) as file:
    text = file.read()


# ============================================================
# 2. SPLIT KNOWLEDGE INTO MEANINGFUL CHUNKS
# ============================================================

raw_chunks = [
    paragraph.strip()
    for paragraph in text.split("\n\n")
    if paragraph.strip()
]

# The first chunk is the document title.
# It should be metadata, not an evidence chunk.

document_title = raw_chunks[0]

documents = raw_chunks[1:]

print(f"Document title: {document_title}")
print(f"Loaded {len(documents)} evidence chunks.")


# ============================================================
# 3. LOAD EMBEDDING MODEL
# ============================================================

print("\nLoading embedding model...")

embedding_model = SentenceTransformer(
    "all-MiniLM-L6-v2"
)


# ============================================================
# 4. CONNECT TO CHROMADB
# ============================================================

print("\nConnecting to ChromaDB...")

client = chromadb.PersistentClient(
    path="models/chroma_db"
)

collection = client.get_or_create_collection(
    name="truthguard_knowledge"
)


# ============================================================
# 5. CREATE EMBEDDINGS
# ============================================================

print("\nCreating embeddings...")

embeddings = embedding_model.encode(
    documents
).tolist()


# ============================================================
# 6. CREATE IDS
# ============================================================

ids = [
    f"doc_{i}"
    for i in range(len(documents))
]


# ============================================================
# 7. CREATE SOURCE METADATA
# ============================================================

metadatas = [
    {
        "source": "TruthGuard Knowledge Base",
        "source_type": "local_knowledge",
        "document": "knowledge.txt",
        "title": document_title,
        "chunk_id": i
    }
    for i in range(len(documents))
]


# ============================================================
# 8. STORE DOCUMENTS
# ============================================================

print("\nStoring knowledge in ChromaDB...")

collection.upsert(
    ids=ids,
    documents=documents,
    embeddings=embeddings,
    metadatas=metadatas
)


# ============================================================
# 9. SUMMARY
# ============================================================

print("\n==========================================")
print("DATABASE BUILD COMPLETE")
print("==========================================")

print(f"Document title     : {document_title}")
print(f"Evidence chunks    : {collection.count()}")
print("Source metadata    : enabled")
print("Knowledge database : ready")