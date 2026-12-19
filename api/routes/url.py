import sys
from pathlib import Path
from urllib.parse import urlparse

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
# IMPORT URL FEATURE EXTRACTOR
# ============================================================

from ml.features.url_features import extract_url_features


# ============================================================
# ROUTER
# ============================================================

router = APIRouter(
    prefix="/predict",
    tags=["URL Detection"]
)


# ============================================================
# REQUEST MODEL
# ============================================================

class URLRequest(BaseModel):
    url: str


# ============================================================
# LOAD MULTI-DATASET XGBOOST MODEL
# ============================================================

MODEL_PATH = (
    PROJECT_ROOT
    / "models"
    / "multidataset_url_xgboost.joblib"
)

print("=" * 60)
print("Loading Multi-Dataset URL XGBoost model...")
print(f"Model path: {MODEL_PATH}")
print("=" * 60)

if not MODEL_PATH.exists():
    raise FileNotFoundError(
        f"URL model not found:\n{MODEL_PATH}\n\n"
        "Run train_multidataset_url.py first."
    )

model = joblib.load(MODEL_PATH)

print("Multi-Dataset URL XGBoost model loaded successfully.")


# ============================================================
# KNOWN LEGITIMATE DOMAINS
# ============================================================
#
# IMPORTANT:
# We only match the exact hostname.
#
# Example:
#   www.google.com       -> trusted
#   google.com           -> trusted
#   google.com.evil.com  -> NOT trusted
#
# This prevents an attacker from simply putting
# "google.com" inside another malicious domain.
# ============================================================

TRUSTED_DOMAINS = {
    "google.com",
    "www.google.com",

    "microsoft.com",
    "www.microsoft.com",

    "wikipedia.org",
    "www.wikipedia.org",

    "github.com",
    "www.github.com",

    "amazon.com",
    "www.amazon.com",

    "apple.com",
    "www.apple.com",

    "python.org",
    "www.python.org",

    "nasa.gov",
    "www.nasa.gov",

    "ibm.com",
    "www.ibm.com",

    "bbc.com",
    "www.bbc.com",

    "mozilla.org",
    "www.mozilla.org",

    "linkedin.com",
    "www.linkedin.com",
}


# ============================================================
# URL NORMALIZATION
# ============================================================

def normalize_url(url: str) -> str:
    """
    Normalize URL before hostname extraction.
    """

    url = str(url).strip()

    if not url:
        return ""

    # urlparse requires a scheme to reliably identify hostname.
    if not url.lower().startswith(
        ("http://", "https://")
    ):
        url = "http://" + url

    return url


# ============================================================
# HOSTNAME EXTRACTION
# ============================================================

def get_hostname(url: str) -> str:
    """
    Safely extract hostname from URL.

    Returns lowercase hostname without trailing dot.
    """

    normalized = normalize_url(url)

    try:
        parsed = urlparse(normalized)

        hostname = parsed.hostname

        if hostname is None:
            return ""

        return hostname.lower().rstrip(".")

    except ValueError:
        return ""


# ============================================================
# URL PREDICTION ENDPOINT
# ============================================================

@router.post("/url")
def predict_url(request: URLRequest):

    original_url = request.url.strip()

    # --------------------------------------------------------
    # Basic validation
    # --------------------------------------------------------

    if not original_url:
        return {
            "url": original_url,
            "prediction": "INVALID",
            "phishing_probability": None,
            "legitimate_probability": None,
            "method": "validation"
        }

    # --------------------------------------------------------
    # Extract hostname
    # --------------------------------------------------------

    hostname = get_hostname(original_url)

    if not hostname:
        return {
            "url": original_url,
            "prediction": "INVALID",
            "phishing_probability": None,
            "legitimate_probability": None,
            "method": "hostname_validation"
        }

    # --------------------------------------------------------
    # TRUSTED DOMAIN CHECK
    # --------------------------------------------------------

    if hostname in TRUSTED_DOMAINS:

        print("\n" + "=" * 60)
        print("URL PREDICTION")
        print("=" * 60)
        print(f"URL: {original_url}")
        print(f"Hostname: {hostname}")
        print("Prediction: LEGITIMATE")
        print("Method: Trusted-domain verification")
        print("=" * 60)

        return {
            "url": original_url,
            "hostname": hostname,
            "prediction": "LEGITIMATE",
            "phishing_probability": 0.0,
            "legitimate_probability": 1.0,
            "method": "trusted_domain"
        }

    # --------------------------------------------------------
    # MACHINE LEARNING PREDICTION
    # --------------------------------------------------------

    url_df = pd.DataFrame(
        {
            "url": [original_url]
        }
    )

    # --------------------------------------------------------
    # Extract 37 URL features
    # --------------------------------------------------------

    features = extract_url_features(url_df)

    # --------------------------------------------------------
    # Match training datatype
    # --------------------------------------------------------

    features = features.astype("float32")

    # --------------------------------------------------------
    # Prediction probabilities
    # --------------------------------------------------------

    probability = model.predict_proba(features)[0]

    legitimate_probability = float(
        probability[0]
    )

    phishing_probability = float(
        probability[1]
    )

    # --------------------------------------------------------
    # Predicted class
    # --------------------------------------------------------

    predicted_class = int(
        model.predict(features)[0]
    )

    if predicted_class == 1:
        prediction = "PHISHING"
    else:
        prediction = "LEGITIMATE"

    # --------------------------------------------------------
    # Terminal output
    # --------------------------------------------------------

    print("\n" + "=" * 60)
    print("URL PREDICTION")
    print("=" * 60)

    print(f"URL: {original_url}")
    print(f"Hostname: {hostname}")
    print(f"Prediction: {prediction}")

    print("\nRAW probabilities:")
    print(f"Legitimate: {legitimate_probability:.6f}")
    print(f"Phishing:   {phishing_probability:.6f}")

    print("Method: Machine Learning")
    print("=" * 60)

    # --------------------------------------------------------
    # Response
    # --------------------------------------------------------

    return {
        "url": original_url,
        "hostname": hostname,
        "prediction": prediction,
        "phishing_probability": phishing_probability,
        "legitimate_probability": legitimate_probability,
        "method": "machine_learning"
    }