import re
import joblib
import pandas as pd

from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity


# ==========================================
# Configuration
# ==========================================

MODEL_FILE = "models/truthguard_classifier.pkl"


# ==========================================
# Load trained classifier
# ==========================================

print("Loading TruthGuard ML classifier...")

classifier = joblib.load(MODEL_FILE)


# ==========================================
# Load embedding model
# ==========================================

print("Loading embedding model...")

embedding_model = SentenceTransformer(
    "all-MiniLM-L6-v2"
)


# ==========================================
# Normalize text
# ==========================================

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


# ==========================================
# Semantic similarity
# ==========================================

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


# ==========================================
# Strong claim detection
# ==========================================

def detect_strong_claim(answer):

    text = normalize(answer)

    strong_words = [
        "always",
        "never",
        "exactly",
        "guaranteed",
        "only",
        "99%",
        "100%",
        "one million"
    ]

    for word in strong_words:
        if word in text:
            return 1

    return 0


# ==========================================
# Negation detection
# ==========================================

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
        "dont"
    ]

    for word in negation_words:
        if word in text:
            return 1

    return 0


# ==========================================
# Label conflict detection
# ==========================================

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


# ==========================================
# Generate ML features
# ==========================================

def generate_features(evidence, answer):

    similarity = calculate_similarity(
        answer,
        evidence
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

    return [
        similarity,
        strong_claim,
        negation,
        label_conflict
    ]


# ==========================================
# Predict relationship
# ==========================================

def predict_relationship(evidence, answer):

    features = generate_features(
        evidence,
        answer
    )

    # These names MUST match the names
    # used when the Random Forest was trained.

    feature_names = [
        "semantic_similarity",
        "strong_claim",
        "negation",
        "label_conflict"
    ]

    # Create a DataFrame so scikit-learn
    # receives the correct feature names.

    feature_data = pd.DataFrame(
        [features],
        columns=feature_names
    )

    # Make prediction

    prediction = classifier.predict(
        feature_data
    )[0]

    # Get class probabilities

    probabilities = classifier.predict_proba(
        feature_data
    )[0]

    classes = classifier.classes_

    probability_dict = {}

    for label, probability in zip(
        classes,
        probabilities
    ):
        probability_dict[label] = float(
            probability
        )

    return (
        prediction,
        probability_dict,
        features
    )


# ==========================================
# Manual Test
# ==========================================

if __name__ == "__main__":

    print("\n================================")
    print("       TRUTHGUARD ML VERIFIER")
    print("================================")

    evidence = input(
        "\nEnter evidence: "
    )

    answer = input(
        "\nEnter answer: "
    )

    prediction, probabilities, features = (
        predict_relationship(
            evidence,
            answer
        )
    )

    print("\n================================")
    print("     ML VERIFICATION RESULT")
    print("================================")

    print(
        f"\nPrediction : {prediction}"
    )

    print(
        f"\nSemantic Similarity : "
        f"{features[0]:.4f}"
    )

    print(
        f"Strong Claim        : "
        f"{features[1]}"
    )

    print(
        f"Negation            : "
        f"{features[2]}"
    )

    print(
        f"Label Conflict      : "
        f"{features[3]}"
    )

    print("\nClass probabilities:")

    for label, probability in probabilities.items():

        print(
            f"{label:<15}: "
            f"{probability * 100:.2f}%"
        )