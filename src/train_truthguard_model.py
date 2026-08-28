import json
import os
import joblib
import pandas as pd

from sklearn.model_selection import (
    train_test_split,
    StratifiedKFold,
    cross_val_score
)

from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    precision_recall_fscore_support
)


# ============================================================
# CONFIGURATION
# ============================================================

INPUT_FILE = "data/truthguard_contradiction_features.json"
MODEL_FILE = "models/truthguard_final_classifier.pkl"

FEATURE_COLUMNS = [
    "semantic_similarity",
    "question_answer_similarity",
    "evidence_coverage",
    "strong_claim",
    "negation",
    "label_conflict",
    "contradiction_signal"
]

TARGET_COLUMN = "label"


# ============================================================
# LOAD DATA
# ============================================================

print("=" * 60)
print("TRUTHGUARD MODEL TRAINING")
print("=" * 60)

print("\nLoading dataset...")

with open(
    INPUT_FILE,
    "r",
    encoding="utf-8"
) as f:
    data = json.load(f)

df = pd.DataFrame(data)

print(f"Records: {len(df)}")


# ============================================================
# VALIDATE DATASET
# ============================================================

required_columns = FEATURE_COLUMNS + [TARGET_COLUMN]

missing_columns = [
    column
    for column in required_columns
    if column not in df.columns
]

if missing_columns:

    print("\nERROR: Missing columns:")
    print(missing_columns)

    raise SystemExit(1)


# ============================================================
# CHECK MISSING VALUES
# ============================================================

print("\nMissing values:")

print(
    df[required_columns]
    .isnull()
    .sum()
)


if df[required_columns].isnull().any().any():

    print("\nERROR: Dataset contains missing values.")

    raise SystemExit(1)


# ============================================================
# FEATURES / TARGET
# ============================================================

X = df[FEATURE_COLUMNS]
y = df[TARGET_COLUMN]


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
    f"Training records : {len(X_train)}"
)

print(
    f"Test records     : {len(X_test)}"
)


# ============================================================
# MODEL
# ============================================================

print("\nCreating Random Forest...")

model = RandomForestClassifier(

    n_estimators=300,

    max_depth=8,

    min_samples_leaf=2,

    class_weight="balanced",

    random_state=42,

    n_jobs=-1
)


# ============================================================
# TRAIN
# ============================================================

print("\nTraining model...")

model.fit(
    X_train,
    y_train
)

print("Training completed.")


# ============================================================
# TEST
# ============================================================

print("\nEvaluating on unseen test set...")

predictions = model.predict(
    X_test
)


accuracy = accuracy_score(
    y_test,
    predictions
)


precision, recall, f1, _ = precision_recall_fscore_support(

    y_test,

    predictions,

    average="weighted",

    zero_division=0
)


# ============================================================
# RESULTS
# ============================================================

print("\n")
print("=" * 60)
print("TRUTHGUARD MODEL RESULTS")
print("=" * 60)

print(
    f"\nAccuracy  : {accuracy * 100:.2f}%"
)

print(
    f"Precision : {precision * 100:.2f}%"
)

print(
    f"Recall    : {recall * 100:.2f}%"
)

print(
    f"F1 Score  : {f1 * 100:.2f}%"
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


print()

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
# CROSS VALIDATION
# ============================================================

print("\nRunning 5-fold cross-validation...")

cv = StratifiedKFold(

    n_splits=5,

    shuffle=True,

    random_state=42
)

cv_scores = cross_val_score(

    model,

    X,

    y,

    cv=cv,

    scoring="f1_weighted"
)


print(
    "\nCross-validation F1 scores:"
)

for i, score in enumerate(
    cv_scores,
    start=1
):

    print(
        f"Fold {i}: {score * 100:.2f}%"
    )


print(
    f"\nMean CV F1: "
    f"{cv_scores.mean() * 100:.2f}%"
)

print(
    f"CV Std Dev: "
    f"{cv_scores.std() * 100:.2f}%"
)


# ============================================================
# FEATURE IMPORTANCE
# ============================================================

print("\nFeature Importance:")

importance = pd.DataFrame({

    "Feature": FEATURE_COLUMNS,

    "Importance": model.feature_importances_

})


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
    model,
    MODEL_FILE
)


print("\n")
print("=" * 60)
print("MODEL SAVED")
print("=" * 60)

print(
    f"Model: {MODEL_FILE}"
)


# ============================================================
# FINAL SUMMARY
# ============================================================

print("\n")
print("=" * 60)
print("TRAINING SUMMARY")
print("=" * 60)

print(
    f"Dataset size       : {len(df)}"
)

print(
    f"Training records   : {len(X_train)}"
)

print(
    f"Test records       : {len(X_test)}"
)

print(
    f"Number of features : {len(FEATURE_COLUMNS)}"
)

print(
    f"Classes            : {y.nunique()}"
)

print(
    f"Test accuracy      : {accuracy * 100:.2f}%"
)

print(
    f"Weighted F1        : {f1 * 100:.2f}%"
)

print(
    f"Mean CV F1         : "
    f"{cv_scores.mean() * 100:.2f}%"
)

print(
    f"Model saved        : {MODEL_FILE}"
)

print("\nTraining completed successfully.")