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

INPUT_FILE = "data/truthguard_diverse_features.json"

MODEL_FILE = "models/truthguard_diverse_classifier.pkl"


# ============================================================
# LOAD FEATURE DATASET
# ============================================================

print("Loading diverse feature dataset...")

if not os.path.exists(INPUT_FILE):

    print("\nERROR: Feature dataset not found!")
    print(f"Expected file: {INPUT_FILE}")
    raise SystemExit


with open(
    INPUT_FILE,
    "r",
    encoding="utf-8"
) as f:

    data = json.load(f)


df = pd.DataFrame(data)

print(
    f"Total records: {len(df)}"
)


# ============================================================
# CHECK DATASET
# ============================================================

required_columns = [
    "semantic_similarity",
    "strong_claim",
    "negation",
    "label_conflict",
    "label"
]

for column in required_columns:

    if column not in df.columns:

        print(
            f"\nERROR: Missing column: {column}"
        )

        raise SystemExit


# ============================================================
# SELECT ML FEATURES
# ============================================================

feature_columns = [
    "semantic_similarity",
    "strong_claim",
    "negation",
    "label_conflict"
]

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

print("\nTraining Random Forest...")

classifier = RandomForestClassifier(
    n_estimators=200,
    max_depth=6,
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
# MAIN RESULTS
# ============================================================

print("\n================================")
print("TRUTHGUARD ML CLASSIFIER")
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

print("Confusion Matrix:")

labels = [
    "CONTRADICTED",
    "INSUFFICIENT",
    "SUPPORTED"
]

matrix = confusion_matrix(
    y_test,
    predictions,
    labels=labels
)

print(
    "                 "
    "CONTRADICTED  INSUFFICIENT  SUPPORTED"
)

for label, row in zip(labels, matrix):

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
        "Importance": classifier.feature_importances_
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


print("\n================================")
print("MODEL SAVED")
print("================================")

print(
    f"Model: {MODEL_FILE}"
)


# ============================================================
# FINAL SUMMARY
# ============================================================

print("\n================================")
print("TRAINING SUMMARY")
print("================================")

print(
    f"Dataset size       : {len(df)}"
)

print(
    f"Training cases     : {len(X_train)}"
)

print(
    f"Testing cases      : {len(X_test)}"
)

print(
    f"Classes            : {y.nunique()}"
)

print(
    f"Test accuracy      : {accuracy * 100:.2f}%"
)

print(
    f"Model saved        : {MODEL_FILE}"
)

print("\nTraining completed successfully.")