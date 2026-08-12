import json
import os

from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity


# ============================================================
# CONFIGURATION
# ============================================================

DATASET_FILE = "data/truthguard_diverse_dataset.json"

OUTPUT_FILE = "data/truthguard_diverse_features.json"


# ============================================================
# LOAD EMBEDDING MODEL
# ============================================================

print("Loading embedding model...")

embedding_model = SentenceTransformer(
    "all-MiniLM-L6-v2"
)


# ============================================================
# SEMANTIC SIMILARITY
# ============================================================

def calculate_similarity(answer, evidence):

    embeddings = embedding_model.encode(
        [answer, evidence]
    )

    score = cosine_similarity(
        [embeddings[0]],
        [embeddings[1]]
    )[0][0]

    return max(
        0.0,
        min(1.0, float(score))
    )


# ============================================================
# STRONG CLAIM DETECTION
# ============================================================

def detect_strong_claim(answer):

    text = answer.lower()

    strong_words = [
        "always",
        "never",
        "exactly",
        "guaranteed",
        "only",
        "99%",
        "100%",
        "one million",
        "perfect",
        "every"
    ]

    for word in strong_words:

        if word in text:
            return 1

    return 0


# ============================================================
# NEGATION DETECTION
# ============================================================

def detect_negation(answer):

    text = answer.lower()

    negation_words = [
        "not",
        "never",
        "no",
        "does not",
        "do not",
        "cannot",
        "can't",
        "doesn't",
        "don't"
    ]

    for word in negation_words:

        if word in text:
            return 1

    return 0


# ============================================================
# LABEL CONFLICT DETECTION
# ============================================================

def detect_label_conflict(evidence, answer):

    evidence_text = evidence.lower()
    answer_text = answer.lower()

    if (
        "labeled" in evidence_text
        and "unlabeled" in answer_text
    ):
        return 1

    if (
        "unlabeled" in evidence_text
        and "labeled" in answer_text
    ):
        return 1

    return 0


# ============================================================
# LOAD DATASET
# ============================================================

print("Loading diverse dataset...")

if not os.path.exists(DATASET_FILE):

    print(
        f"\nERROR: Dataset not found:\n"
        f"{DATASET_FILE}"
    )

    raise SystemExit


with open(
    DATASET_FILE,
    "r",
    encoding="utf-8"
) as file:

    dataset = json.load(file)


print(
    f"Dataset records: {len(dataset)}"
)


# ============================================================
# GENERATE FEATURES
# ============================================================

print("Generating features...")


feature_dataset = []


total = len(dataset)


for index, item in enumerate(
    dataset,
    start=1
):

    question = item["question"]

    evidence = item["evidence"]

    answer = item["answer"]

    label = item["label"]


    # --------------------------------------------
    # Calculate semantic similarity
    # --------------------------------------------

    similarity = calculate_similarity(
        answer,
        evidence
    )


    # --------------------------------------------
    # Detect strong claim
    # --------------------------------------------

    strong_claim = detect_strong_claim(
        answer
    )


    # --------------------------------------------
    # Detect negation
    # --------------------------------------------

    negation = detect_negation(
        answer
    )


    # --------------------------------------------
    # Detect label conflict
    # --------------------------------------------

    label_conflict = detect_label_conflict(
        evidence,
        answer
    )


    # --------------------------------------------
    # Create feature record
    # --------------------------------------------

    feature_record = {

        "id": item["id"],

        "question": question,

        "evidence": evidence,

        "answer": answer,

        "semantic_similarity": similarity,

        "strong_claim": strong_claim,

        "negation": negation,

        "label_conflict": label_conflict,

        "label": label
    }


    feature_dataset.append(
        feature_record
    )


    # --------------------------------------------
    # Progress
    # --------------------------------------------

    if index % 25 == 0 or index == total:

        print(
            f"Processed {index}/{total}"
        )


# ============================================================
# SAVE FEATURES
# ============================================================

os.makedirs(
    "data",
    exist_ok=True
)


with open(
    OUTPUT_FILE,
    "w",
    encoding="utf-8"
) as file:

    json.dump(
        feature_dataset,
        file,
        indent=4,
        ensure_ascii=False
    )


# ============================================================
# FINAL OUTPUT
# ============================================================

print("\n================================")
print("FEATURE GENERATION COMPLETE")
print("================================")

print(
    f"Total records : {len(feature_dataset)}"
)

print(
    f"Saved to      : {OUTPUT_FILE}"
)


# ============================================================
# SHOW EXAMPLE
# ============================================================

if feature_dataset:

    print("\nExample feature record:")

    print(
        json.dumps(
            feature_dataset[0],
            indent=2,
            ensure_ascii=False
        )
    )