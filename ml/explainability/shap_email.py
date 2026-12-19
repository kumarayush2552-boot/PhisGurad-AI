from pathlib import Path
import sys

import joblib
import pandas as pd
import shap
import matplotlib.pyplot as plt


# ============================================================
# PROJECT ROOT
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))


# ============================================================
# PATHS
# ============================================================

MODEL_PATH = PROJECT_ROOT / "models" / "email_xgboost.joblib"

DATA_PATH = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "champa_email_features.parquet"
)

OUTPUT_DIR = (
    PROJECT_ROOT
    / "data"
    / "evaluation"
    / "shap"
)

OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=True
)


# ============================================================
# THE 43 EMAIL FEATURES
# ============================================================

FEATURE_COLUMNS = [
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
# LOAD MODEL
# ============================================================

print("\nLoading XGBoost email model...")

model = joblib.load(MODEL_PATH)

print("Model loaded successfully.")


# ============================================================
# LOAD DATA
# ============================================================

print("\nLoading Champa email dataset...")

df = pd.read_parquet(DATA_PATH)

print(f"Dataset shape: {df.shape}")


# ============================================================
# CHECK FEATURES
# ============================================================

missing_features = [
    feature
    for feature in FEATURE_COLUMNS
    if feature not in df.columns
]

if missing_features:
    print("\nERROR: Missing features:")
    for feature in missing_features:
        print("-", feature)

    sys.exit(1)


print(f"Number of features: {len(FEATURE_COLUMNS)}")


# ============================================================
# CREATE FEATURE MATRIX
# ============================================================

X = df[FEATURE_COLUMNS].copy()


# ============================================================
# SAMPLE 500 EMAILS
# ============================================================

X_sample = X.sample(
    n=500,
    random_state=42
)

print(f"Samples selected for SHAP: {len(X_sample)}")


# ============================================================
# CREATE SHAP EXPLAINER
# ============================================================

print("\nCreating SHAP TreeExplainer...")

explainer = shap.TreeExplainer(model)


# ============================================================
# CALCULATE SHAP VALUES
# ============================================================

print("Calculating SHAP values...")

shap_values = explainer.shap_values(X_sample)


# ============================================================
# HANDLE SHAP OUTPUT
# ============================================================

if isinstance(shap_values, list):

    # Binary classification
    values = shap_values[1]

else:

    values = shap_values


# ============================================================
# GLOBAL FEATURE IMPORTANCE
# ============================================================

importance = pd.DataFrame({
    "feature": FEATURE_COLUMNS,
    "mean_abs_shap": abs(values).mean(axis=0)
})


importance = importance.sort_values(
    "mean_abs_shap",
    ascending=False
)


# ============================================================
# PRINT RESULTS
# ============================================================

print("\n" + "=" * 60)
print("EMAIL SHAP ANALYSIS")
print("=" * 60)

print(f"\nSamples explained: {len(X_sample)}")
print(f"Number of features: {len(FEATURE_COLUMNS)}")

print("\nTop 15 most important features:")

print(
    importance
    .head(15)
    .to_string(index=False)
)


# ============================================================
# SAVE FEATURE IMPORTANCE
# ============================================================

csv_file = (
    OUTPUT_DIR
    / "email_shap_feature_importance.csv"
)

importance.to_csv(
    csv_file,
    index=False
)

print(f"\nSaved: {csv_file}")


# ============================================================
# SHAP SUMMARY PLOT
# ============================================================

print("\nCreating SHAP summary plot...")

plt.figure()

shap.summary_plot(
    values,
    X_sample,
    show=False
)

plt.tight_layout()


plot_file = (
    OUTPUT_DIR
    / "email_shap_summary.png"
)

plt.savefig(
    plot_file,
    dpi=300,
    bbox_inches="tight"
)

plt.close()


print(f"Saved SHAP summary plot: {plot_file}")


# ============================================================
# FINAL MESSAGE
# ============================================================

print("\n" + "=" * 60)
print("EMAIL SHAP ANALYSIS COMPLETED SUCCESSFULLY")
print("=" * 60)