import json
from pathlib import Path

import joblib
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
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

DATA_PATH = Path("data/processed/uci_url_features.parquet")
MODEL_DIR = Path("models")
EVAL_DIR = Path("ml/evaluation")

MODEL_DIR.mkdir(parents=True, exist_ok=True)
EVAL_DIR.mkdir(parents=True, exist_ok=True)


# ============================================================
# LOAD DATA
# ============================================================

print("Loading UCI dataset...")

df = pd.read_parquet(DATA_PATH)

print(f"Dataset shape: {df.shape}")
print("\nOriginal label distribution:")
print(df["label"].value_counts().sort_index())


# ============================================================
# NORMALIZE LABELS
# ============================================================

# UCI uses:
# -1 = legitimate
#  1 = phishing
#
# Convert to:
# 0 = legitimate
# 1 = phishing

unique_labels = set(df["label"].unique())

if unique_labels == {-1, 1}:
    y = (df["label"] == 1).astype(int)

elif unique_labels == {0, 1}:
    y = df["label"].astype(int)

else:
    raise ValueError(
        f"Unexpected label values: {sorted(unique_labels)}"
    )


# ============================================================
# FEATURES
# ============================================================

# Remove target column
X = df.drop(columns=["label"])

# Make sure all features are numeric
X = X.apply(pd.to_numeric, errors="coerce")

# Remove rows containing invalid feature values
valid_rows = X.notna().all(axis=1)

X = X.loc[valid_rows]
y = y.loc[valid_rows]

print(f"\nFinal dataset shape: {X.shape}")

print("\nNormalized label distribution:")
print(y.value_counts().sort_index())


# ============================================================
# TRAIN / TEST SPLIT
# ============================================================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y,
)

print("\nTrain size:", len(X_train))
print("Test size:", len(X_test))


# ============================================================
# MODELS
# ============================================================

models = {
    "logistic_regression": Pipeline(
        [
            ("scaler", StandardScaler()),
            (
                "model",
                LogisticRegression(
                    max_iter=1000,
                    random_state=42,
                ),
            ),
        ]
    ),

    "random_forest": RandomForestClassifier(
        n_estimators=200,
        random_state=42,
        n_jobs=-1,
    ),

    "xgboost": XGBClassifier(
        n_estimators=300,
        max_depth=8,
        learning_rate=0.1,
        subsample=0.8,
        colsample_bytree=0.8,
        eval_metric="logloss",
        random_state=42,
        n_jobs=-1,
    ),
}


# ============================================================
# TRAIN + EVALUATE
# ============================================================

results = {}

for name, model in models.items():

    print("\n" + "=" * 60)
    print(f"Training {name}")
    print("=" * 60)

    model.fit(X_train, y_train)

    # Predictions
    y_pred = model.predict(X_test)

    # Probability for ROC-AUC
    if hasattr(model, "predict_proba"):
        y_prob = model.predict_proba(X_test)[:, 1]
    else:
        y_prob = None

    # Metrics
    accuracy = accuracy_score(y_test, y_pred)
    precision = precision_score(y_test, y_pred, zero_division=0)
    recall = recall_score(y_test, y_pred, zero_division=0)
    f1 = f1_score(y_test, y_pred, zero_division=0)

    if y_prob is not None:
        roc_auc = roc_auc_score(y_test, y_prob)
    else:
        roc_auc = None

    cm = confusion_matrix(y_test, y_pred)

    results[name] = {
        "accuracy": float(accuracy),
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(f1),
        "roc_auc": float(roc_auc) if roc_auc is not None else None,
        "confusion_matrix": cm.tolist(),
    }

    # Save model
    model_path = MODEL_DIR / f"uci_{name}.joblib"
    joblib.dump(model, model_path)

    print(f"Model saved: {model_path}")

    print(f"Accuracy : {accuracy:.4f}")
    print(f"Precision: {precision:.4f}")
    print(f"Recall   : {recall:.4f}")
    print(f"F1 Score : {f1:.4f}")
    print(f"ROC-AUC  : {roc_auc:.4f}")
    print("Confusion Matrix:")
    print(cm)


# ============================================================
# SAVE RESULTS
# ============================================================

results_path = EVAL_DIR / "uci_model_results.json"

with open(results_path, "w") as f:
    json.dump(results, f, indent=4)

print("\n" + "=" * 60)
print("UCI TRAINING COMPLETE")
print("=" * 60)

print(f"Results saved to: {results_path}")

print("\nFinal Results:")

for name, metrics in results.items():
    print(
        f"{name:22s} "
        f"Accuracy={metrics['accuracy']:.4f} "
        f"Precision={metrics['precision']:.4f} "
        f"Recall={metrics['recall']:.4f} "
        f"F1={metrics['f1']:.4f} "
        f"ROC-AUC={metrics['roc_auc']:.4f}"
    )