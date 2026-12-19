import sys
from pathlib import Path

import joblib
import pandas as pd
from fastapi import APIRouter
from pydantic import BaseModel


# ============================================================
# PROJECT ROOT
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

sys.path.insert(0, str(PROJECT_ROOT))


# ============================================================
# EMAIL FEATURE EXTRACTOR
# ============================================================

from ml.features.email_features import extract_email_features


# ============================================================
# ROUTER
# ============================================================

router = APIRouter(
    prefix="/predict",
    tags=["Email Detection"]
)


# ============================================================
# REQUEST MODEL
# ============================================================

class EmailRequest(BaseModel):
    subject: str = ""
    sender: str = ""
    body: str = ""


# ============================================================
# LOAD MODEL
# ============================================================

MODEL_PATH = PROJECT_ROOT / "models" / "email_xgboost.joblib"

print("Loading Email XGBoost model...")

model = joblib.load(MODEL_PATH)

print("Email XGBoost model loaded successfully.")


# ============================================================
# PREDICTION
# ============================================================

@router.post("/email")
def predict_email(request: EmailRequest):

    # --------------------------------------------------------
    # Create DataFrame
    # --------------------------------------------------------

    email_df = pd.DataFrame({
        "subject": [request.subject],
        "sender": [request.sender],
        "body": [request.body]
    })

    # --------------------------------------------------------
    # Extract the same 43 features used during training
    # --------------------------------------------------------

    features = extract_email_features(email_df)

    # --------------------------------------------------------
    # Keep only the 43 model features
    # --------------------------------------------------------

    feature_columns = [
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

    features = features[feature_columns]

    # --------------------------------------------------------
    # Get probabilities
    # --------------------------------------------------------

    probability = model.predict_proba(features)[0]

    legitimate_probability = float(probability[0])
    phishing_probability = float(probability[1])

    # --------------------------------------------------------
    # Get prediction
    # --------------------------------------------------------

    predicted_class = model.predict(features)[0]

    if predicted_class == 1:
        prediction = "PHISHING"
    else:
        prediction = "LEGITIMATE"

    # --------------------------------------------------------
    # Print raw probabilities
    # --------------------------------------------------------

    print("\n" + "=" * 60)
    print("EMAIL PREDICTION")
    print("=" * 60)

    print(f"Subject: {request.subject}")
    print(f"Sender: {request.sender}")
    print(f"Prediction: {prediction}")

    print("\nRAW probabilities:")
    print(f"Legitimate: {repr(legitimate_probability)}")
    print(f"Phishing:   {repr(phishing_probability)}")

    print("=" * 60)

    # --------------------------------------------------------
    # Response
    # --------------------------------------------------------

    return {
        "prediction": prediction,
        "phishing_probability": phishing_probability,
        "legitimate_probability": legitimate_probability
    }