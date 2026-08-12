import json
import os
import joblib
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)


# ============================================================
# FILES
# ============================================================

INPUT_FILE = "data/truthguard_contradiction_features.json"

MODEL_FILE = "models/truthguard_contradiction_classifier.pkl"


# ============================================================
# LOAD DATASET
# ============================================================

print("Loading contradiction-aware feature dataset...")

if not os.path.exists(INPUT_FILE):

    print("\nERROR: Feature dataset not found:")
    print(INPUT_FILE)

    raise SystemExit


with open(
    INPUT_FILE,
    "r",
    encoding="utf-8"
) as file:

    data = json.load(file)


df = pd.DataFrame(data)


print(
    f"Total records: {len(df)}"
)


# ============================================================
# FEATURES
# ============================================================

feature_columns = [

    "semantic_similarity",

    "question_answer_similarity",

    "evidence_coverage",

    "strong_claim",

    "negation",

    "label_conflict",

    "contradiction_signal"
]


# ============================================================
# CHECK FEATURES
# ============================================================

for column in feature_columns:

    if column not in df.columns:

        print(
            f"\nERROR: Missing feature: {column}"
        )

        raise SystemExit


X = df[feature_columns]

y = df["label"]


# ============================================================
# CLASS DISTRIBUTION
# ============================================================

print("\nClass distribution:")

print(
    y.value_counts()
)


# ============================================================
# TRAIN / TEST SPLIT
# ============================================================

X_train, X_test, y_train, y_test = train_test_split(

    X,

    y,

    test_size=0.20,

    random_state=42,

    stratify=y
)


print("\nDataset split:")

print(
    f"Training cases : {len(X_train)}"
)

print(
    f"Testing cases  : {len(X_test)}"
)


# ============================================================
# TRAIN RANDOM FOREST
# ============================================================

print("\nTraining Contradiction-Aware Random Forest...")


classifier = RandomForestClassifier(

    n_estimators=300,

    max_depth=8,

    min_samples_leaf=2,

    random_state=42,

    class_weight="balanced"
)


classifier.fit(

    X_train,

    y_train
)


print("Training complete.")


# ============================================================
# EVALUATION
# ============================================================

print("\nEvaluating classifier...")


predictions = classifier.predict(

    X_test
)


accuracy = accuracy_score(

    y_test,

    predictions
)


# ============================================================
# RESULTS
# ============================================================

print("\n================================")
print("TRUTHGUARD CONTRADICTION-AWARE")
print("ML CLASSIFIER")
print("================================")


print(
    f"\nAccuracy: {accuracy * 100:.2f}%"
)


# ============================================================
# CLASSIFICATION REPORT
# ============================================================

print("\nClassification Report:")


print(
    classification_report(

        y_test,

        predictions,

        zero_division=0
    )
)


# ============================================================
# CONFUSION MATRIX
# ============================================================

labels = [

    "CONTRADICTED",

    "INSUFFICIENT",

    "SUPPORTED"
]


print("Confusion Matrix:")


matrix = confusion_matrix(

    y_test,

    predictions,

    labels=labels
)


print(

    "                 "
    "CONTRADICTED  INSUFFICIENT  SUPPORTED"
)


for label, row in zip(

    labels,

    matrix
):

    print(

        f"{label:<18}"

        f"{row[0]:<14}"

        f"{row[1]:<13}"

        f"{row[2]}"
    )


# ============================================================
# FEATURE IMPORTANCE
# ============================================================

print("\nFeature Importance:")


importance = pd.DataFrame(

    {

        "Feature": feature_columns,

        "Importance":
            classifier.feature_importances_
    }
)


importance = importance.sort_values(

    by="Importance",

    ascending=False
)


print(

    importance.to_string(

        index=False
    )
)


# ============================================================
# SAVE MODEL
# ============================================================

os.makedirs(

    "models",

    exist_ok=True
)


joblib.dump(

    classifier,

    MODEL_FILE
)


# ============================================================
# FINAL SUMMARY
# ============================================================

print("\n================================")
print("CONTRADICTION-AWARE MODEL SAVED")
print("================================")


print(
    f"Model: {MODEL_FILE}"
)


print(
    f"\nDataset size       : {len(df)}"
)


print(
    f"Training cases     : {len(X_train)}"
)


print(
    f"Testing cases      : {len(X_test)}"
)


print(
    f"Number of features : {len(feature_columns)}"
)


print(
    f"Test accuracy      : {accuracy * 100:.2f}%"
)


print("\nTraining completed successfully.")