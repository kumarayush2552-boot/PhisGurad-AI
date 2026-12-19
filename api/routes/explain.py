import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import shap

from fastapi import APIRouter
from pydantic import BaseModel


# ============================================================
# PROJECT ROOT
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

sys.path.insert(0, str(PROJECT_ROOT))


# ============================================================
# IMPORT FEATURE EXTRACTORS
# ============================================================

from ml.features.url_features import extract_url_features
from ml.features.email_features import extract_email_features


# ============================================================
# ROUTER
# ============================================================

router = APIRouter(
    prefix="/explain",
    tags=["Explainable AI"]
)


# ============================================================
# MODEL PATHS
# ============================================================

URL_MODEL_PATH = (
    PROJECT_ROOT
    / "models"
    / "multidataset_url_xgboost.joblib"
)

EMAIL_MODEL_PATH = (
    PROJECT_ROOT
    / "models"
    / "email_xgboost.joblib"
)


# ============================================================
# LOAD MODELS
# ============================================================

print("=" * 60)
print("Loading SHAP models...")
print("=" * 60)

if not URL_MODEL_PATH.exists():
    raise FileNotFoundError(
        f"URL model not found:\n{URL_MODEL_PATH}"
    )

if not EMAIL_MODEL_PATH.exists():
    raise FileNotFoundError(
        f"Email model not found:\n{EMAIL_MODEL_PATH}"
    )


url_model = joblib.load(URL_MODEL_PATH)
email_model = joblib.load(EMAIL_MODEL_PATH)

print("URL SHAP model loaded:")
print(URL_MODEL_PATH)

print("Email SHAP model loaded:")
print(EMAIL_MODEL_PATH)

print("=" * 60)


# ============================================================
# REQUEST MODELS
# ============================================================

class URLExplainRequest(BaseModel):
    url: str


class EmailExplainRequest(BaseModel):
    subject: str
    sender: str
    body: str


# ============================================================
# URL SHAP
# ============================================================

@router.post("/url")
def explain_url(request: URLExplainRequest):

    # --------------------------------------------------------
    # Create URL DataFrame
    # --------------------------------------------------------

    url_df = pd.DataFrame({
        "url": [request.url]
    })

    # --------------------------------------------------------
    # Extract features
    # --------------------------------------------------------

    features = extract_url_features(url_df)

    features = features.astype("float32")

    # --------------------------------------------------------
    # Prediction
    # --------------------------------------------------------

    probability = url_model.predict_proba(features)[0]

    legitimate_probability = float(probability[0])
    phishing_probability = float(probability[1])

    predicted_class = int(
        url_model.predict(features)[0]
    )

    if predicted_class == 1:
        prediction = "PHISHING"
    else:
        prediction = "LEGITIMATE"

    # --------------------------------------------------------
    # SHAP
    # --------------------------------------------------------

    explainer = shap.TreeExplainer(url_model)

    shap_values = explainer.shap_values(features)

    # --------------------------------------------------------
    # Handle SHAP output format
    # --------------------------------------------------------

    if isinstance(shap_values, list):

        # Binary classifier
        values = shap_values[1][0]

    else:

        shap_values = np.asarray(shap_values)

        if shap_values.ndim == 3:
            values = shap_values[0, :, 1]

        else:
            values = shap_values[0]

    # --------------------------------------------------------
    # Create SHAP result table
    # --------------------------------------------------------

    feature_names = features.columns.tolist()

    shap_data = []

    for feature_name, shap_value, feature_value in zip(
        feature_names,
        values,
        features.iloc[0].values
    ):

        shap_value = float(shap_value)

        if shap_value > 0:
            direction = "PHISHING"
        else:
            direction = "LEGITIMATE"

        shap_data.append({
            "feature": feature_name,
            "value": float(feature_value),
            "shap_value": shap_value,
            "direction": direction
        })

    # --------------------------------------------------------
    # Sort by absolute SHAP value
    # --------------------------------------------------------

    shap_data.sort(
        key=lambda x: abs(x["shap_value"]),
        reverse=True
    )

    # --------------------------------------------------------
    # Return top 10
    # --------------------------------------------------------

    top_features = shap_data[:10]

    # --------------------------------------------------------
    # Terminal output
    # --------------------------------------------------------

    print("\n" + "=" * 60)
    print("URL SHAP EXPLANATION")
    print("=" * 60)

    print(f"URL: {request.url}")
    print(f"Prediction: {prediction}")
    print(
        f"Phishing probability: "
        f"{phishing_probability:.6f}"
    )

    print("\nTop SHAP features:")

    for item in top_features:

        print(
            f"{item['feature']:30s} "
            f"{item['shap_value']:+.6f} "
            f"{item['direction']}"
        )

    print("=" * 60)

    return {
        "url": request.url,
        "prediction": prediction,
        "phishing_probability": phishing_probability,
        "legitimate_probability": legitimate_probability,
        "top_features": top_features
    }


# ============================================================
# EMAIL SHAP
# ============================================================

@router.post("/email")
def explain_email(request: EmailExplainRequest):

    # --------------------------------------------------------
    # Create email DataFrame
    # --------------------------------------------------------

    email_df = pd.DataFrame({
        "subject": [request.subject],
        "sender": [request.sender],
        "body": [request.body]
    })

    # --------------------------------------------------------
    # Extract numeric email features
    # --------------------------------------------------------

    features = extract_email_features(email_df)

    # --------------------------------------------------------
    # Select exactly the 43 features used by email XGBoost
    # --------------------------------------------------------

    email_features = [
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
        "has_attachments"
    ]

    features = features[email_features]

    features = features.astype("float32")

    # --------------------------------------------------------
    # Prediction
    # --------------------------------------------------------

    probability = email_model.predict_proba(features)[0]

    legitimate_probability = float(probability[0])
    phishing_probability = float(probability[1])

    predicted_class = int(
        email_model.predict(features)[0]
    )

    if predicted_class == 1:
        prediction = "PHISHING"
    else:
        prediction = "LEGITIMATE"

    # --------------------------------------------------------
    # SHAP
    # --------------------------------------------------------

    explainer = shap.TreeExplainer(email_model)

    shap_values = explainer.shap_values(features)

    if isinstance(shap_values, list):

        values = shap_values[1][0]

    else:

        shap_values = np.asarray(shap_values)

        if shap_values.ndim == 3:
            values = shap_values[0, :, 1]

        else:
            values = shap_values[0]

    # --------------------------------------------------------
    # Create SHAP results
    # --------------------------------------------------------

    shap_data = []

    for feature_name, shap_value, feature_value in zip(
        features.columns.tolist(),
        values,
        features.iloc[0].values
    ):

        shap_value = float(shap_value)

        if shap_value > 0:
            direction = "PHISHING"
        else:
            direction = "LEGITIMATE"

        shap_data.append({
            "feature": feature_name,
            "value": float(feature_value),
            "shap_value": shap_value,
            "direction": direction
        })

    # --------------------------------------------------------
    # Sort
    # --------------------------------------------------------

    shap_data.sort(
        key=lambda x: abs(x["shap_value"]),
        reverse=True
    )

    top_features = shap_data[:10]

    # --------------------------------------------------------
    # Terminal output
    # --------------------------------------------------------

    print("\n" + "=" * 60)
    print("EMAIL SHAP EXPLANATION")
    print("=" * 60)

    print(f"Prediction: {prediction}")

    print(
        f"Phishing probability: "
        f"{phishing_probability:.6f}"
    )

    print("\nTop SHAP features:")

    for item in top_features:

        print(
            f"{item['feature']:30s} "
            f"{item['shap_value']:+.6f} "
            f"{item['direction']}"
        )

    print("=" * 60)

    return {
        "prediction": prediction,
        "phishing_probability": phishing_probability,
        "legitimate_probability": legitimate_probability,
        "top_features": top_features
    }