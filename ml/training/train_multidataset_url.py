import json
from pathlib import Path

import joblib
import pandas as pd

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

PHIUSIIL_PATH = Path(
    "data/processed/phiusiil_url_features.parquet"
)

FED_TRAIN_PATH = Path(
    "data/processed/fed_url_features_train.parquet"
)

FED_TEST_PATH = Path(
    "data/processed/fed_url_features_test.parquet"
)

MODEL_DIR = Path("models")
EVAL_DIR = Path("ml/evaluation")

MODEL_DIR.mkdir(
    parents=True,
    exist_ok=True
)

EVAL_DIR.mkdir(
    parents=True,
    exist_ok=True
)


# ============================================================
# LOAD DATASETS
# ============================================================

print("=" * 60)
print("LOADING DATASETS")
print("=" * 60)

phiusiil = pd.read_parquet(
    PHIUSIIL_PATH
)

fed_train = pd.read_parquet(
    FED_TRAIN_PATH
)

fed_test = pd.read_parquet(
    FED_TEST_PATH
)

print(
    f"PhiUSIIL:        {phiusiil.shape}"
)

print(
    f"Federated train: {fed_train.shape}"
)

print(
    f"Federated test:  {fed_test.shape}"
)


# ============================================================
# FIND COMMON FEATURES
# ============================================================

phi_features = [
    col
    for col in phiusiil.columns
    if col != "label"
]

common_features = [
    col
    for col in phi_features
    if (
        col in fed_train.columns
        and col in fed_test.columns
    )
]


print("\n" + "=" * 60)
print("FEATURE CHECK")
print("=" * 60)

print(
    f"PhiUSIIL features: {len(phi_features)}"
)

print(
    f"Common features:   {len(common_features)}"
)

if len(common_features) == 0:

    raise ValueError(
        "No common URL features found."
    )

if len(common_features) != 37:

    print(
        f"WARNING: Expected 37 features, "
        f"found {len(common_features)}."
    )


print("\nFeatures used:")

for i, feature in enumerate(
    common_features,
    start=1
):

    print(
        f"{i:02d}. {feature}"
    )


# ============================================================
# PREPARE PHIUSIIL
# ============================================================

print("\nPreparing PhiUSIIL...")

X_phi = (
    phiusiil[common_features]
    .copy()
)

y_phi = (
    phiusiil["label"]
    .astype(int)
)

X_phi = X_phi.apply(
    pd.to_numeric,
    errors="coerce"
)

valid_phi = (
    X_phi.notna().all(axis=1)
)

X_phi = X_phi.loc[
    valid_phi
]

y_phi = y_phi.loc[
    valid_phi
]


# ============================================================
# PREPARE FEDERATED TRAIN
# ============================================================

print(
    "Preparing Federated training data..."
)

X_fed_train = (
    fed_train[common_features]
    .copy()
)

y_fed_train = (
    fed_train["label"]
    .astype(int)
)

X_fed_train = X_fed_train.apply(
    pd.to_numeric,
    errors="coerce"
)

valid_fed_train = (
    X_fed_train.notna().all(axis=1)
)

X_fed_train = X_fed_train.loc[
    valid_fed_train
]

y_fed_train = y_fed_train.loc[
    valid_fed_train
]


# ============================================================
# PREPARE FEDERATED TEST
# ============================================================

print(
    "Preparing Federated test data..."
)

X_fed_test = (
    fed_test[common_features]
    .copy()
)

y_fed_test = (
    fed_test["label"]
    .astype(int)
)

X_fed_test = X_fed_test.apply(
    pd.to_numeric,
    errors="coerce"
)

valid_fed_test = (
    X_fed_test.notna().all(axis=1)
)

X_fed_test = X_fed_test.loc[
    valid_fed_test
]

y_fed_test = y_fed_test.loc[
    valid_fed_test
]


# ============================================================
# COMBINE TRAINING DATA
# ============================================================

print(
    "\nCombining training datasets..."
)

X_combined = pd.concat(
    [
        X_phi,
        X_fed_train
    ],
    ignore_index=True
)

y_combined = pd.concat(
    [
        y_phi,
        y_fed_train
    ],
    ignore_index=True
)


# ============================================================
# FLOAT32
# ============================================================

X_combined = (
    X_combined
    .astype("float32")
)

X_fed_test = (
    X_fed_test
    .astype("float32")
)


# ============================================================
# DATA SUMMARY
# ============================================================

print("\n" + "=" * 60)
print("DATA SUMMARY")
print("=" * 60)

print(
    f"PhiUSIIL training samples: "
    f"{len(X_phi):,}"
)

print(
    f"Federated training samples: "
    f"{len(X_fed_train):,}"
)

print(
    f"Combined training samples: "
    f"{len(X_combined):,}"
)

print(
    f"Federated test samples: "
    f"{len(X_fed_test):,}"
)

print("\nCombined label distribution:")

print(
    y_combined
    .value_counts()
    .sort_index()
)

print(
    "\nFederated test label distribution:"
)

print(
    y_fed_test
    .value_counts()
    .sort_index()
)


# ============================================================
# MODELS
# ============================================================

models = {

    "logistic_regression":

        Pipeline(
            [
                (
                    "scaler",
                    StandardScaler()
                ),

                (
                    "model",
                    LogisticRegression(
                        max_iter=1000,
                        random_state=42,
                        n_jobs=-1
                    )
                )
            ]
        ),

    "random_forest":

        RandomForestClassifier(
            n_estimators=100,
            random_state=42,
            n_jobs=-1
        ),

    "xgboost":

        XGBClassifier(
            n_estimators=200,
            max_depth=8,
            learning_rate=0.1,
            subsample=0.8,
            colsample_bytree=0.8,
            eval_metric="logloss",
            random_state=42,
            n_jobs=-1
        )
}


# ============================================================
# TRAIN
# ============================================================

results = {}


for name, model in models.items():

    print("\n")
    print("=" * 60)

    print(
        f"STARTING: {name}"
    )

    print("=" * 60)

    print(
        "Training...",
        flush=True
    )

    model.fit(
        X_combined,
        y_combined
    )

    print(
        "Training finished.",
        flush=True
    )

    # --------------------------------------------------------
    # Prediction
    # --------------------------------------------------------

    print(
        "Generating predictions...",
        flush=True
    )

    y_pred = model.predict(
        X_fed_test
    )

    y_prob = (
        model
        .predict_proba(
            X_fed_test
        )[:, 1]
    )

    # --------------------------------------------------------
    # Metrics
    # --------------------------------------------------------

    accuracy = accuracy_score(
        y_fed_test,
        y_pred
    )

    precision = precision_score(
        y_fed_test,
        y_pred,
        zero_division=0
    )

    recall = recall_score(
        y_fed_test,
        y_pred,
        zero_division=0
    )

    f1 = f1_score(
        y_fed_test,
        y_pred,
        zero_division=0
    )

    roc_auc = roc_auc_score(
        y_fed_test,
        y_prob
    )

    cm = confusion_matrix(
        y_fed_test,
        y_pred
    )

    # --------------------------------------------------------
    # Store results
    # --------------------------------------------------------

    results[name] = {

        "accuracy":
            float(accuracy),

        "precision":
            float(precision),

        "recall":
            float(recall),

        "f1":
            float(f1),

        "roc_auc":
            float(roc_auc),

        "confusion_matrix":
            cm.tolist()
    }

    # --------------------------------------------------------
    # Save model
    # --------------------------------------------------------

    model_path = (
        MODEL_DIR
        / f"multidataset_url_{name}.joblib"
    )

    joblib.dump(
        model,
        model_path
    )

    # --------------------------------------------------------
    # Print
    # --------------------------------------------------------

    print("\nRESULTS")
    print("-" * 40)

    print(
        f"Accuracy : {accuracy:.4f}"
    )

    print(
        f"Precision: {precision:.4f}"
    )

    print(
        f"Recall   : {recall:.4f}"
    )

    print(
        f"F1 Score : {f1:.4f}"
    )

    print(
        f"ROC-AUC  : {roc_auc:.4f}"
    )

    print("\nConfusion Matrix:")

    print(cm)

    print(
        f"\nModel saved to: {model_path}"
    )


# ============================================================
# SAVE RESULTS
# ============================================================

results_path = (
    EVAL_DIR
    / "multidataset_url_results.json"
)

with open(
    results_path,
    "w"
) as f:

    json.dump(
        results,
        f,
        indent=4
    )


# ============================================================
# FINAL SUMMARY
# ============================================================

print("\n")

print("=" * 60)
print(
    "MULTI-DATASET URL TRAINING COMPLETE"
)
print("=" * 60)

print(
    f"Results saved to: {results_path}"
)

print("\nFinal Results:")
print("-" * 60)

for name, metrics in results.items():

    print(
        f"{name:22s} "
        f"Accuracy={metrics['accuracy']:.4f} "
        f"Precision={metrics['precision']:.4f} "
        f"Recall={metrics['recall']:.4f} "
        f"F1={metrics['f1']:.4f} "
        f"ROC-AUC={metrics['roc_auc']:.4f}"
    )

print("=" * 60)