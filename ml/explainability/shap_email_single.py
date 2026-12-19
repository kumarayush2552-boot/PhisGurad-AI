from pathlib import Path
import sys

import joblib
import pandas as pd
import shap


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
# 43 EMAIL FEATURES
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
# LOAD MODEL + DATA
# ============================================================

print("\nLoading XGBoost email model...")

model = joblib.load(MODEL_PATH)

print("Model loaded successfully.")

print("\nLoading email dataset...")

df = pd.read_parquet(DATA_PATH)

print(f"Dataset shape: {df.shape}")


# ============================================================
# CHECK FEATURES
# ============================================================

missing = [
    feature
    for feature in FEATURE_COLUMNS
    if feature not in df.columns
]

if missing:
    print("\nERROR: Missing features:")

    for feature in missing:
        print("-", feature)

    sys.exit(1)


# ============================================================
# SELECT ONE EMAIL
# ============================================================

# Change this index to explain another email
EMAIL_INDEX = 0

email = df.iloc[EMAIL_INDEX]

X = df.loc[[EMAIL_INDEX], FEATURE_COLUMNS].copy()


# ============================================================
# DISPLAY ORIGINAL EMAIL
# ============================================================

print("\n" + "=" * 65)
print("INDIVIDUAL EMAIL SHAP EXPLANATION")
print("=" * 65)

print(f"\nEmail index: {EMAIL_INDEX}")

print("\nSubject:")
print(email["subject"])

print("\nSender:")
print(email["sender"])

print("\nBody preview:")

body = str(email["body"])

print(body[:500])

if len(body) > 500:
    print("...")


# ============================================================
# MODEL PREDICTION
# ============================================================

prediction = model.predict(X)[0]

probabilities = model.predict_proba(X)[0]

legitimate_probability = probabilities[0]

phishing_probability = probabilities[1]

if prediction == 1:
    label = "PHISHING"
else:
    label = "LEGITIMATE"


print("\n" + "-" * 65)

print(f"Prediction: {label}")

print(
    f"Phishing probability: "
    f"{phishing_probability:.4f}"
)

print(
    f"Legitimate probability: "
    f"{legitimate_probability:.4f}"
)


# ============================================================
# SHAP EXPLANATION
# ============================================================

print("\nCalculating SHAP explanation...")

explainer = shap.TreeExplainer(model)

shap_values = explainer.shap_values(X)


# Handle binary classification output
if isinstance(shap_values, list):

    values = shap_values[1][0]

else:

    values = shap_values[0]


# ============================================================
# CREATE EXPLANATION TABLE
# ============================================================

explanation = pd.DataFrame({
    "feature": FEATURE_COLUMNS,
    "value": X.iloc[0].values,
    "shap_value": values
})


# Absolute contribution
explanation["abs_shap"] = (
    explanation["shap_value"].abs()
)


# Sort by strongest contribution
explanation = explanation.sort_values(
    "abs_shap",
    ascending=False
)


# ============================================================
# PRINT TOP FEATURES
# ============================================================

print("\nTop feature contributions:")

print(
    explanation[
        [
            "feature",
            "value",
            "shap_value"
        ]
    ]
    .head(15)
    .to_string(index=False)
)


# ============================================================
# SEPARATE POSITIVE / NEGATIVE CONTRIBUTIONS
# ============================================================

positive = explanation[
    explanation["shap_value"] > 0
].sort_values(
    "shap_value",
    ascending=False
)

negative = explanation[
    explanation["shap_value"] < 0
].sort_values(
    "shap_value"
)


print("\n" + "-" * 65)

print("Features pushing toward PHISHING:")

if len(positive) == 0:

    print("None")

else:

    print(
        positive[
            [
                "feature",
                "value",
                "shap_value"
            ]
        ]
        .head(10)
        .to_string(index=False)
    )


print("\nFeatures pushing toward LEGITIMATE:")

if len(negative) == 0:

    print("None")

else:

    print(
        negative[
            [
                "feature",
                "value",
                "shap_value"
            ]
        ]
        .head(10)
        .to_string(index=False)
    )


# ============================================================
# SAVE RESULTS
# ============================================================

output_file = (
    OUTPUT_DIR
    / "single_email_shap_explanation.csv"
)

explanation.to_csv(
    output_file,
    index=False
)


print("\n" + "-" * 65)

print(f"Saved: {output_file}")

print("\n" + "=" * 65)
print("INDIVIDUAL EMAIL SHAP ANALYSIS COMPLETED")
print("=" * 65)