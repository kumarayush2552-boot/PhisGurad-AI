from pathlib import Path
import json
import joblib
import numpy as np
import pandas as pd

from scipy.sparse import hstack, csr_matrix

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
)


# ============================================================
# PATHS
# ============================================================

ROOT = Path(__file__).resolve().parents[2]

MEAJOR_PATH = (
    ROOT
    / "data"
    / "processed"
    / "meajor_email_features.parquet"
)

MODEL_DIR = ROOT / "models"

OUTPUT_PATH = (
    ROOT
    / "ml"
    / "evaluation"
    / "email_generalization_results.json"
)


# ============================================================
# MODELS
# ============================================================

LOGISTIC_PATH = (
    MODEL_DIR
    / "email_logistic_regression.joblib"
)

RF_PATH = (
    MODEL_DIR
    / "email_random_forest.joblib"
)

XGB_PATH = (
    MODEL_DIR
    / "email_xgboost.joblib"
)

TFIDF_PATH = (
    MODEL_DIR
    / "email_tfidf_vectorizer.joblib"
)

SCALER_PATH = (
    MODEL_DIR
    / "email_metadata_scaler.joblib"
)


# ============================================================
# EXACT CHAMPA FEATURES
# ============================================================

NUMERIC_FEATURES = [
    "subject_length",
    "body_length",
    "subject_word_count",
    "body_word_count",
    "body_digit_count",
    "body_uppercase_count",
    "body_special_char_count",
    "body_exclamation_count",
    "body_question_count",
    "body_digit_ratio",
    "body_uppercase_ratio",
    "body_url_count",
    "has_url",
    "has_html",
    "has_script",
    "has_form",
    "term_urgent",
    "term_verify",
    "term_verification",
    "term_account",
    "term_password",
    "term_login",
    "term_signin",
    "term_security",
    "term_suspended",
    "term_suspension",
    "term_confirm",
    "term_confirmation",
    "term_click_here",
    "term_update_your",
    "term_payment",
    "term_billing",
    "term_bank",
    "term_wallet",
    "term_invoice",
    "term_limited_time",
    "term_action_required",
    "term_reset",
    "sender_length",
    "sender_has_at",
    "sender_digit_count",
    "attachment_count",
    "has_attachments",
]


# ============================================================
# LOAD MEAJOR
# ============================================================

print("=" * 70)
print("LOADING MEAJOR INDEPENDENT TEST DATA")
print("=" * 70)

df = pd.read_parquet(MEAJOR_PATH)

print(f"Dataset shape: {df.shape}")

print("\nAvailable columns:")
print(df.columns.tolist())


# ============================================================
# CHECK REQUIRED COLUMNS
# ============================================================

missing = [
    col
    for col in NUMERIC_FEATURES
    if col not in df.columns
]

if missing:

    print("\nMissing required features:")

    for col in missing:
        print(f"  - {col}")

    raise ValueError(
        "MeAJOR does not contain all required "
        "Champa metadata features."
    )


# ============================================================
# LABEL
# ============================================================

if "label" not in df.columns:

    raise ValueError(
        "MeAJOR label column not found."
    )

df["label"] = pd.to_numeric(
    df["label"],
    errors="coerce"
)

df = df.dropna(
    subset=["label"]
).copy()

df["label"] = df["label"].astype(int)

print("\nMeAJOR label distribution:")
print(df["label"].value_counts())


# ============================================================
# BUILD TEXT
# ============================================================

print("\n" + "=" * 70)
print("BUILDING MEAJOR TEXT FEATURES")
print("=" * 70)


def get_text_column(column):

    if column in df.columns:

        return (
            df[column]
            .fillna("")
            .astype(str)
        )

    return pd.Series(
        "",
        index=df.index
    )


subject = get_text_column("subject")
body = get_text_column("body")
sender = get_text_column("sender")


df["combined_text"] = (
    "SUBJECT " + subject
    + " SENDER " + sender
    + " BODY " + body
)

df["combined_text"] = (
    df["combined_text"]
    .str.replace(
        r"\s+",
        " ",
        regex=True
    )
    .str.strip()
)

print("MeAJOR email text prepared.")


# ============================================================
# LOAD TF-IDF
# ============================================================

print("\n" + "=" * 70)
print("LOADING CHAMPA TF-IDF VECTORIZER")
print("=" * 70)

vectorizer = joblib.load(
    TFIDF_PATH
)

X_meajor_tfidf = vectorizer.transform(
    df["combined_text"]
)

print(
    f"MeAJOR TF-IDF shape: "
    f"{X_meajor_tfidf.shape}"
)


# ============================================================
# METADATA
# ============================================================

print("\n" + "=" * 70)
print("PREPARING MEAJOR METADATA")
print("=" * 70)

X_meajor_numeric = df[
    NUMERIC_FEATURES
].copy()

X_meajor_numeric = (
    X_meajor_numeric
    .replace(
        [np.inf, -np.inf],
        np.nan
    )
    .fillna(0)
)

print(
    f"Metadata shape: "
    f"{X_meajor_numeric.shape}"
)


# ============================================================
# LOAD SCALER
# ============================================================

scaler = joblib.load(
    SCALER_PATH
)

X_meajor_numeric_scaled = scaler.transform(
    X_meajor_numeric
)

X_meajor_numeric_scaled = csr_matrix(
    X_meajor_numeric_scaled.astype(
        np.float32
    )
)


# ============================================================
# COMBINE FOR LOGISTIC REGRESSION
# ============================================================

X_meajor_logistic = hstack(
    [
        X_meajor_tfidf,
        X_meajor_numeric_scaled,
    ],
    format="csr",
)

print(
    f"Final Logistic Regression input: "
    f"{X_meajor_logistic.shape}"
)


# ============================================================
# LOAD MODELS
# ============================================================

print("\n" + "=" * 70)
print("LOADING CHAMPA MODELS")
print("=" * 70)

logistic_model = joblib.load(
    LOGISTIC_PATH
)

rf_model = joblib.load(
    RF_PATH
)

xgb_model = joblib.load(
    XGB_PATH
)

print("All models loaded.")


# ============================================================
# TRUE LABELS
# ============================================================

y_test = df["label"].values


# ============================================================
# EVALUATION FUNCTION
# ============================================================

results = {}


def evaluate(
    name,
    model,
    X,
):

    print("\n" + "-" * 70)
    print(f"TESTING: {name}")
    print("-" * 70)

    predictions = model.predict(X)

    probabilities = model.predict_proba(X)[:, 1]

    accuracy = accuracy_score(
        y_test,
        predictions
    )

    precision = precision_score(
        y_test,
        predictions,
        zero_division=0
    )

    recall = recall_score(
        y_test,
        predictions,
        zero_division=0
    )

    f1 = f1_score(
        y_test,
        predictions,
        zero_division=0
    )

    roc_auc = roc_auc_score(
        y_test,
        probabilities
    )

    cm = confusion_matrix(
        y_test,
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


# ============================================================
# LOGISTIC REGRESSION
# ============================================================

evaluate(
    "Logistic Regression",
    logistic_model,
    X_meajor_logistic,
)


# ============================================================
# RANDOM FOREST
# ============================================================

# RF was trained using the raw numeric metadata,
# NOT the scaled metadata and NOT TF-IDF.

X_meajor_rf = X_meajor_numeric.values

evaluate(
    "Random Forest",
    rf_model,
    X_meajor_rf,
)


# ============================================================
# XGBOOST
# ============================================================

# XGBoost was also trained using raw numeric metadata.

X_meajor_xgb = X_meajor_numeric.values

evaluate(
    "XGBoost",
    xgb_model,
    X_meajor_xgb,
)


# ============================================================
# SAVE RESULTS
# ============================================================

print("\n" + "=" * 70)
print("SAVING GENERALIZATION RESULTS")
print("=" * 70)

with open(
    OUTPUT_PATH,
    "w",
    encoding="utf-8"
) as f:

    json.dump(
        results,
        f,
        indent=4
    )

print(
    f"Saved: {OUTPUT_PATH}"
)


# ============================================================
# FINAL SUMMARY
# ============================================================

print("\n" + "=" * 70)
print("CHAMPA → MEAJOR GENERALIZATION COMPLETE")
print("=" * 70)

for name, metrics in results.items():

    print(
        f"{name}: "
        f"Accuracy={metrics['accuracy']:.4f}, "
        f"Precision={metrics['precision']:.4f}, "
        f"Recall={metrics['recall']:.4f}, "
        f"F1={metrics['f1']:.4f}, "
        f"ROC-AUC={metrics['roc_auc']:.4f}"
    )