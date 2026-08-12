import json
import os
import re

from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity


# ============================================================
# CONFIGURATION
# ============================================================

INPUT_FILE = "data/truthguard_diverse_dataset.json"

OUTPUT_FILE = "data/truthguard_advanced_features.json"


# ============================================================
# LOAD EMBEDDING MODEL
# ============================================================

print("Loading embedding model...")

embedding_model = SentenceTransformer(
    "all-MiniLM-L6-v2"
)


# ============================================================
# TEXT NORMALIZATION
# ============================================================

def normalize(text):

    text = text.lower()

    text = re.sub(
        r"[^a-z0-9\s]",
        " ",
        text
    )

    text = re.sub(
        r"\s+",
        " ",
        text
    ).strip()

    return text


# ============================================================
# SEMANTIC SIMILARITY
# ============================================================

def calculate_similarity(text1, text2):

    embeddings = embedding_model.encode(
        [text1, text2]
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

    text = normalize(answer)

    strong_words = [
        "always",
        "never",
        "exactly",
        "guaranteed",
        "guarantees",
        "only",
        "best",
        "better",
        "100%",
        "99%",
        "one million",
        "every",
        "all",
        "none",
        "completely",
        "perfect"
    ]

    for word in strong_words:

        if word in text:
            return 1

    return 0


# ============================================================
# NEGATION DETECTION
# ============================================================

def detect_negation(answer):

    text = normalize(answer)

    negation_words = [
        "not",
        "never",
        "no",
        "does not",
        "do not",
        "cannot",
        "cant",
        "doesnt",
        "dont",
        "without"
    ]

    for word in negation_words:

        if word in text:
            return 1

    return 0


# ============================================================
# LABEL CONFLICT
# ============================================================

def detect_label_conflict(evidence, answer):

    evidence_text = normalize(evidence)

    answer_text = normalize(answer)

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
# EVIDENCE COVERAGE
# ============================================================

def calculate_evidence_coverage(
    evidence,
    answer
):

    evidence_words = set(
        normalize(evidence).split()
    )

    answer_words = set(
        normalize(answer).split()
    )

    if not answer_words:
        return 0.0

    common_words = (
        evidence_words.intersection(
            answer_words
        )
    )

    coverage = (
        len(common_words)
        / len(answer_words)
    )

    return max(
        0.0,
        min(1.0, float(coverage))
    )


# ============================================================
# QUESTION-ANSWER SIMILARITY
# ============================================================

def calculate_question_answer_similarity(
    question,
    answer
):

    return calculate_similarity(
        question,
        answer
    )


# ============================================================
# GENERATE ADVANCED FEATURES
# ============================================================

def generate_features(item):

    question = item["question"]

    evidence = item["evidence"]

    answer = item["answer"]


    semantic_similarity = calculate_similarity(
        answer,
        evidence
    )


    question_answer_similarity = (
        calculate_question_answer_similarity(
            question,
            answer
        )
    )


    evidence_coverage = (
        calculate_evidence_coverage(
            evidence,
            answer
        )
    )


    strong_claim = detect_strong_claim(
        answer
    )


    negation = detect_negation(
        answer
    )


    label_conflict = detect_label_conflict(
        evidence,
        answer
    )


    return {

        "semantic_similarity":
            semantic_similarity,

        "question_answer_similarity":
            question_answer_similarity,

        "evidence_coverage":
            evidence_coverage,

        "strong_claim":
            strong_claim,

        "negation":
            negation,

        "label_conflict":
            label_conflict
    }


# ============================================================
# LOAD DATASET
# ============================================================

print("Loading diverse dataset...")

if not os.path.exists(INPUT_FILE):

    print(
        f"\nERROR: Dataset not found:\n"
        f"{INPUT_FILE}"
    )

    raise SystemExit


with open(
    INPUT_FILE,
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

print("Generating advanced features...")

feature_dataset = []

total = len(dataset)


for index, item in enumerate(
    dataset,
    start=1
):

    features = generate_features(
        item
    )


    record = {

        "id": item["id"],

        "question": item["question"],

        "evidence": item["evidence"],

        "answer": item["answer"],

        "semantic_similarity":
            features["semantic_similarity"],

        "question_answer_similarity":
            features["question_answer_similarity"],

        "evidence_coverage":
            features["evidence_coverage"],

        "strong_claim":
            features["strong_claim"],

        "negation":
            features["negation"],

        "label_conflict":
            features["label_conflict"],

        "label": item["label"]
    }


    feature_dataset.append(
        record
    )


    if index % 20 == 0 or index == total:

        print(
            f"Processed {index}/{total}"
        )


# ============================================================
# SAVE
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
print("ADVANCED FEATURE GENERATION")
print("================================")

print(
    f"Total records : {len(feature_dataset)}"
)

print(
    f"Saved to      : {OUTPUT_FILE}"
)


if feature_dataset:

    print("\nExample feature record:")

    print(
        json.dumps(
            feature_dataset[0],
            indent=2,
            ensure_ascii=False
        )
    )