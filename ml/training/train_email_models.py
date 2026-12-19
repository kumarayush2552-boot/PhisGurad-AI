from pathlib import Path
import json
import joblib
import numpy as np
import pandas as pd

from scipy.sparse import hstack, csr_matrix
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
)

from xgboost import XGBClassifier


# ============================================================
# PATHS
# ============================================================

ROOT = Path(__file__).resolve().parents[2]

DATA_PATH = ROOT / "data" / "processed" / "champa_email_features.parquet"

MODEL_DIR = ROOT / "models"
EVAL_DIR = ROOT / "ml" / "evaluation"

MODEL_DIR.mkdir(parents=True, exist_ok=True)
EVAL_DIR.mkdir(parents=True, exist_ok=True)


# ============================================================
# SETTINGS
# ============================================================

TEXT_COLUMNS = [
    "subject",
    "body",
    "sender",
]

MAX_TFIDF_FEATURES = 20000


# ============================================================
# LOAD DATA
# ============================================================

print("=" * 70)
print("LOADING CHAMPA EMAIL DATA")
print("=" * 70)

df = pd.read_parquet(DATA_PATH)

print(f"Dataset shape: {df.shape}")
print("\nColumns:")
print(df.columns.tolist())


# ============================================================
# CHECK LABEL
# ============================================================

if "label" not in df.columns:
    raise ValueError("Column 'label' not found in dataset.")

df["label"] = pd.to_numeric(
    df["label"],
    errors="coerce"
)

df = df.dropna(subset=["label"])

df["label"] = df["label"].astype(int)

print("\nLabel distribution:")
print(df["label"].value_counts())


# ============================================================
# BUILD EMAIL TEXT
# ============================================================

print("\n" + "=" * 70)
print("BUILDING EMAIL TEXT")
print("=" * 70)


def get_column(df, column):
    if column in df.columns:
        return df[column].fillna("").astype(str)
    return pd.Series("", index=df.index)


subject = get_column(df, "subject")
body = get_column(df, "body")
sender = get_column(df, "sender")

df["combined_text"] = (
    "SUBJECT " + subject +
    " SENDER " + sender +
    " BODY " + body
)

df["combined_text"] = (
    df["combined_text"]
    .str.replace(r"\s+", " ", regex=True)
    .str.strip()
)

print("Combined email text created.")


# ============================================================
# FIND NUMERIC FEATURES
# ============================================================

EXCLUDE_COLUMNS = {
    "label",
    "combined_text",
    "subject",
    "body",
    "sender",
    "source_dataset",
}

numeric_columns = []

for column in df.columns:
    if column in EXCLUDE_COLUMNS:
        continue

    if pd.api.types.is_numeric_dtype(df[column]):
        numeric_columns.append(column)

print(f"\nNumeric metadata features: {len(numeric_columns)}")

print(numeric_columns)


# ============================================================
# PREPARE DATA
# ============================================================

X_text = df["combined_text"]

X_numeric = df[numeric_columns].copy()

X_numeric = X_numeric.replace(
    [np.inf, -np.inf],
    np.nan
)

X_numeric = X_numeric.fillna(0)

y = df["label"]


# ============================================================
# TRAIN / VALIDATION SPLIT
# ============================================================

print("\n" + "=" * 70)
print("TRAIN / VALIDATION SPLIT")
print("=" * 70)

(
    X_text_train,
    X_text_val,
    X_numeric_train,
    X_numeric_val,
    y_train,
    y_val,
) = train_test_split(
    X_text,
    X_numeric,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y,
)

print(f"Training samples:   {len(y_train):,}")
print(f"Validation samples: {len(y_val):,}")


# ============================================================
# TF-IDF
# ============================================================

print("\n" + "=" * 70)
print("BUILDING TF-IDF FEATURES")
print("=" * 70)

vectorizer = TfidfVectorizer(
    max_features=MAX_TFIDF_FEATURES,
    ngram_range=(1, 2),
    min_df=2,
    sublinear_tf=True,
    strip_accents="unicode",
)

X_train_tfidf = vectorizer.fit_transform(X_text_train)

X_val_tfidf = vectorizer.transform(X_text_val)

print(f"TF-IDF training shape:   {X_train_tfidf.shape}")
print(f"TF-IDF validation shape: {X_val_tfidf.shape}")


# ============================================================
# SCALE NUMERIC FEATURES
# ============================================================

print("\n" + "=" * 70)
print("SCALING NUMERIC FEATURES")
print("=" * 70)

scaler = StandardScaler()

X_train_numeric = scaler.fit_transform(
    X_numeric_train
)

X_val_numeric = scaler.transform(
    X_numeric_val
)

X_train_numeric = csr_matrix(
    X_train_numeric.astype(np.float32)
)

X_val_numeric = csr_matrix(
    X_val_numeric.astype(np.float32)
)


# ============================================================
# COMBINE TF-IDF + METADATA
# ============================================================

print("\n" + "=" * 70)
print("COMBINING FEATURES")
print("=" * 70)

X_train = hstack(
    [
        X_train_tfidf,
        X_train_numeric,
    ],
    format="csr",
)

X_val = hstack(
    [
        X_val_tfidf,
        X_val_numeric,
    ],
    format="csr",
)

print(f"Final training shape:   {X_train.shape}")
print(f"Final validation shape: {X_val.shape}")


# ============================================================
# EVALUATION FUNCTION
# ============================================================

results = {}


def evaluate_model(name, model):

    print("\n" + "-" * 70)
    print(f"TRAINING: {name}")
    print("-" * 70)

    model.fit(
        X_train,
        y_train
    )

    predictions = model.predict(
        X_val
    )

    probabilities = model.predict_proba(
        X_val
    )[:, 1]

    accuracy = accuracy_score(
        y_val,
        predictions
    )

    precision = precision_score(
        y_val,
        predictions,
        zero_division=0
    )

    recall = recall_score(
        y_val,
        predictions,
        zero_division=0
    )

    f1 = f1_score(
        y_val,
        predictions,
        zero_division=0
    )

    roc_auc = roc_auc_score(
        y_val,
        probabilities
    )

    cm = confusion_matrix(
        y_val,
        predictions
    )

    print(f"Accuracy:  {accuracy:.4f}")
    print(f"Precision: {precision:.4f}")
    print(f"Recall:    {recall:.4f}")
    print(f"F1 Score:  {f1:.4f}")
    print(f"ROC-AUC:   {roc_auc:.4f}")

    print("\nConfusion Matrix:")
    print(cm)

    results[name] = {
        "accuracy": float(accuracy),
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(f1),
        "roc_auc": float(roc_auc),
        "confusion_matrix": cm.tolist(),
    }

    return model


# ============================================================
# LOGISTIC REGRESSION
# ============================================================

logistic_model = LogisticRegression(
    max_iter=1000,
    solver="liblinear",
)

logistic_model = evaluate_model(
    "Logistic Regression",
    logistic_model
)


# ============================================================
# RANDOM FOREST
# ============================================================

# Random Forest does not handle sparse TF-IDF efficiently.
# Therefore, train it only on the numeric metadata features.

print("\n" + "-" * 70)
print("TRAINING: Random Forest")
print("-" * 70)

rf_model = RandomForestClassifier(
    n_estimators=150,
    random_state=42,
    n_jobs=-1,
)

rf_model.fit(
    X_numeric_train,
    y_train
)

rf_predictions = rf_model.predict(
    X_numeric_val
)

rf_probabilities = rf_model.predict_proba(
    X_numeric_val
)[:, 1]

rf_accuracy = accuracy_score(
    y_val,
    rf_predictions
)

rf_precision = precision_score(
    y_val,
    rf_predictions,
    zero_division=0
)

rf_recall = recall_score(
    y_val,
    rf_predictions,
    zero_division=0
)

rf_f1 = f1_score(
    y_val,
    rf_predictions,
    zero_division=0
)

rf_auc = roc_auc_score(
    y_val,
    rf_probabilities
)

rf_cm = confusion_matrix(
    y_val,
    rf_predictions
)

print(f"Accuracy:  {rf_accuracy:.4f}")
print(f"Precision: {rf_precision:.4f}")
print(f"Recall:    {rf_recall:.4f}")
print(f"F1 Score:  {rf_f1:.4f}")
print(f"ROC-AUC:   {rf_auc:.4f}")

print("\nConfusion Matrix:")
print(rf_cm)

results["Random Forest"] = {
    "accuracy": float(rf_accuracy),
    "precision": float(rf_precision),
    "recall": float(rf_recall),
    "f1": float(rf_f1),
    "roc_auc": float(rf_auc),
    "confusion_matrix": rf_cm.tolist(),
}


# ============================================================
# XGBOOST
# ============================================================

print("\n" + "-" * 70)
print("TRAINING: XGBoost")
print("-" * 70)

xgb_model = XGBClassifier(
    n_estimators=200,
    max_depth=8,
    learning_rate=0.1,
    subsample=0.8,
    colsample_bytree=0.8,
    eval_metric="logloss",
    n_jobs=-1,
    random_state=42,
)

xgb_model.fit(
    X_numeric_train,
    y_train
)

xgb_predictions = xgb_model.predict(
    X_numeric_val
)

xgb_probabilities = xgb_model.predict_proba(
    X_numeric_val
)[:, 1]

xgb_accuracy = accuracy_score(
    y_val,
    xgb_predictions
)

xgb_precision = precision_score(
    y_val,
    xgb_predictions,
    zero_division=0
)

xgb_recall = recall_score(
    y_val,
    xgb_predictions,
    zero_division=0
)

xgb_f1 = f1_score(
    y_val,
    xgb_predictions,
    zero_division=0
)

xgb_auc = roc_auc_score(
    y_val,
    xgb_probabilities
)

xgb_cm = confusion_matrix(
    y_val,
    xgb_predictions
)

print(f"Accuracy:  {xgb_accuracy:.4f}")
print(f"Precision: {xgb_precision:.4f}")
print(f"Recall:    {xgb_recall:.4f}")
print(f"F1 Score:  {xgb_f1:.4f}")
print(f"ROC-AUC:   {xgb_auc:.4f}")

print("\nConfusion Matrix:")
print(xgb_cm)

results["XGBoost"] = {
    "accuracy": float(xgb_accuracy),
    "precision": float(xgb_precision),
    "recall": float(xgb_recall),
    "f1": float(xgb_f1),
    "roc_auc": float(xgb_auc),
    "confusion_matrix": xgb_cm.tolist(),
}


# ============================================================
# SAVE MODELS
# ============================================================

print("\n" + "=" * 70)
print("SAVING MODELS")
print("=" * 70)

joblib.dump(
    logistic_model,
    MODEL_DIR / "email_logistic_regression.joblib"
)

joblib.dump(
    rf_model,
    MODEL_DIR / "email_random_forest.joblib"
)

joblib.dump(
    xgb_model,
    MODEL_DIR / "email_xgboost.joblib"
)

joblib.dump(
    vectorizer,
    MODEL_DIR / "email_tfidf_vectorizer.joblib"
)

joblib.dump(
    scaler,
    MODEL_DIR / "email_metadata_scaler.joblib"
)

print("Models saved.")


# ============================================================
# SAVE RESULTS
# ============================================================

results_path = EVAL_DIR / "email_model_results.json"

with open(
    results_path,
    "w",
    encoding="utf-8"
) as f:

    json.dump(
        results,
        f,
        indent=4
    )


# ============================================================
# FINAL SUMMARY
# ============================================================

print("\n" + "=" * 70)
print("EMAIL MODEL TRAINING COMPLETE")
print("=" * 70)

for model_name, metrics in results.items():

    print(
        f"{model_name}: "
        f"Accuracy={metrics['accuracy']:.4f}, "
        f"F1={metrics['f1']:.4f}, "
        f"ROC-AUC={metrics['roc_auc']:.4f}"
    )

print("\nSaved files:")

print(
    MODEL_DIR / "email_logistic_regression.joblib"
)

print(
    MODEL_DIR / "email_random_forest.joblib"
)

print(
    MODEL_DIR / "email_xgboost.joblib"
)

print(
    MODEL_DIR / "email_tfidf_vectorizer.joblib"
)

print(
    MODEL_DIR / "email_metadata_scaler.joblib"
)

print(
    results_path
)