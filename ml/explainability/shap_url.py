from pathlib import Path
import sys

import joblib
import pandas as pd
import shap


# Project root
PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))


# Paths
MODEL_PATH = PROJECT_ROOT / "models" / "url_xgboost.joblib"
DATA_PATH = PROJECT_ROOT / "data" / "processed" / "phiusiil_url_features.parquet"


# Load model
model = joblib.load(MODEL_PATH)

# Load URL feature data
df = pd.read_parquet(DATA_PATH)

# Same feature columns used during training
feature_columns = [c for c in df.columns if c != "label"]

X = df[feature_columns].copy()

# Take a small sample for explanation
X_sample = X.sample(n=500, random_state=42)


# Create SHAP explainer
explainer = shap.TreeExplainer(model)

# Calculate SHAP values
shap_values = explainer.shap_values(X_sample)


print("\nSHAP analysis completed successfully.")
print("Samples explained:", len(X_sample))
print("Number of features:", len(feature_columns))

# Global feature importance
importance = pd.DataFrame({
    "feature": feature_columns,
    "mean_abs_shap": abs(shap_values).mean(axis=0)
})

importance = importance.sort_values(
    "mean_abs_shap",
    ascending=False
)

print("\nTop 15 most important features:")
print(importance.head(15).to_string(index=False))

# Save importance results
output_dir = PROJECT_ROOT / "data" / "evaluation" / "shap"
output_dir.mkdir(parents=True, exist_ok=True)

output_file = output_dir / "url_shap_feature_importance.csv"

importance.to_csv(output_file, index=False)

print(f"\nSaved: {output_file}")

# Create SHAP summary plot
import matplotlib.pyplot as plt

plt.figure()

shap.summary_plot(
    shap_values,
    X_sample,
    show=False
)

plt.tight_layout()

plot_file = output_dir / "url_shap_summary.png"

plt.savefig(
    plot_file,
    dpi=300,
    bbox_inches="tight"
)

plt.close()

print(f"Saved SHAP summary plot: {plot_file}")