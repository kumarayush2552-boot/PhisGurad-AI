from pathlib import Path
import sys

import joblib
import pandas as pd
import shap


# Project root
PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))


# Load model
MODEL_PATH = PROJECT_ROOT / "models" / "url_xgboost.joblib"
model = joblib.load(MODEL_PATH)

# Import your existing feature extractor
from ml.features.url_features import extract_url_features


# --------------------------------------------------
# CHANGE THIS URL TO TEST ANOTHER URL
# --------------------------------------------------
TEST_URL = "https://example.com/login"


# Convert URL to DataFrame
url_df = pd.DataFrame({
    "url": [TEST_URL]
})

# Extract the SAME 37 features used by the model
features = extract_url_features(url_df)

# Make sure feature order matches the trained model
X = features.copy()


# --------------------------------------------------
# Prediction
# --------------------------------------------------

prediction = model.predict(X)[0]
probability = model.predict_proba(X)[0]

phishing_probability = probability[1]
legitimate_probability = probability[0]

label = "PHISHING" if prediction == 1 else "LEGITIMATE"


print("\n" + "=" * 60)
print("URL SHAP EXPLANATION")
print("=" * 60)

print(f"\nURL: {TEST_URL}")
print(f"Prediction: {label}")
print(f"Phishing probability: {phishing_probability:.4f}")
print(f"Legitimate probability: {legitimate_probability:.4f}")


# --------------------------------------------------
# SHAP
# --------------------------------------------------

explainer = shap.TreeExplainer(model)

shap_values = explainer.shap_values(X)


# Handle different SHAP output formats
if isinstance(shap_values, list):
    values = shap_values[1][0]
else:
    values = shap_values[0]

# Create contribution table
explanation = pd.DataFrame({
    "feature": X.columns,
    "value": X.iloc[0].values,
    "shap_value": values
})

# Sort by absolute contribution
explanation["abs_shap"] = explanation["shap_value"].abs()

explanation = explanation.sort_values(
    "abs_shap",
    ascending=False
)


print("\nTop feature contributions:")

print(
    explanation[
        ["feature", "value", "shap_value"]
    ].head(15).to_string(index=False)
)


# --------------------------------------------------
# Save explanation
# --------------------------------------------------

output_dir = PROJECT_ROOT / "data" / "evaluation" / "shap"
output_dir.mkdir(parents=True, exist_ok=True)

output_file = output_dir / "single_url_shap_explanation.csv"

explanation.to_csv(
    output_file,
    index=False
)

print(f"\nSaved: {output_file}")
print("=" * 60)