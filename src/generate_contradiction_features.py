import json
import os
import re

from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity


# ============================================================
# FILES
# ============================================================

INPUT_FILE = "data/truthguard_diverse_dataset.json"

OUTPUT_FILE = "data/truthguard_contradiction_features.json"


# ============================================================
# LOAD EMBEDDING MODEL
# ============================================================

print("Loading embedding model...")

embedding_model = SentenceTransformer(
    "all-MiniLM-L6-v2"
)


# ============================================================
# NORMALIZE TEXT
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
# STRONG CLAIM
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
# NEGATION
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

def detect_label_conflict(
    evidence,
    answer
):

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
# CONTRADICTION SIGNAL
# ============================================================

def detect_contradiction_signal(
    evidence,
    answer
):

    evidence_text = normalize(evidence)

    answer_text = normalize(answer)


    # --------------------------------------------------------
    # Direct labeled / unlabeled conflict
    # --------------------------------------------------------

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


    # --------------------------------------------------------
    # Common opposite-word pairs
    # --------------------------------------------------------

    opposite_pairs = [

        ("plaintext", "ciphertext"),

        ("ciphertext", "plaintext"),

        ("first in first out", "last in first out"),

        ("last in first out", "first in first out"),

        ("local", "remote"),

        ("remote", "local"),

        ("increase", "decrease"),

        ("decrease", "increase"),

        ("increases", "decreases"),

        ("decreases", "increases"),

        ("enabled", "disabled"),

        ("disabled", "enabled"),

        ("allow", "deny"),

        ("deny", "allow"),

        ("accept", "reject"),

        ("reject", "accept"),

        ("true", "false"),

        ("false", "true")
    ]


    for evidence_word, answer_word in opposite_pairs:

        if (
            evidence_word in evidence_text
            and answer_word in answer_text
        ):
            return 1


    # --------------------------------------------------------
    # Negation conflict
    # --------------------------------------------------------

    evidence_negation = detect_negation(
        evidence
    )

    answer_negation = detect_negation(
        answer
    )


    if evidence_negation != answer_negation:

        # Only treat it as a contradiction signal
        # when the statements are also semantically related.

        similarity = calculate_similarity(
            evidence,
            answer
        )

        if similarity >= 0.70:

            return 1


    return 0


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

print(
    "Generating contradiction-aware features..."
)


feature_dataset = []

total = len(dataset)


for index, item in enumerate(
    dataset,
    start=1
):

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


    contradiction_signal = (
        detect_contradiction_signal(
            evidence,
            answer
        )
    )


    record = {

        "id": item["id"],

        "question": question,

        "evidence": evidence,

        "answer": answer,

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
            label_conflict,

        "contradiction_signal":
            contradiction_signal,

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
print("CONTRADICTION FEATURE GENERATION")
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