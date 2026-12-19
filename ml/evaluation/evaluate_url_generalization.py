from pathlib import Path
import json
import joblib
import numpy as np
import pandas as pd

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
    classification_report
)


# ============================================================
# PATHS
# ============================================================

BASE_DIR = Path(__file__).resolve().parents[2]

PROCESSED_DIR = (
    BASE_DIR
    / "data"
    / "processed"
)

MODEL_DIR = (
    BASE_DIR
    / "models"
)

RESULT_DIR = (
    BASE_DIR
    / "ml"
    / "evaluation"
)

RESULT_DIR.mkdir(
    parents=True,
    exist_ok=True
)


# ============================================================
# DATA PREPARATION
# ============================================================

def prepare_data(df):

    if "label" not in df.columns:

        raise ValueError(
            "Dataset must contain 'label'."
        )

    X = df.drop(
        columns=["label"]
    ).copy()

    y = (
        pd.to_numeric(
            df["label"],
            errors="coerce"
        )
        .astype(int)
    )

    # --------------------------------------------------------
    # Numeric conversion
    # --------------------------------------------------------

    for column in X.columns:

        X[column] = pd.to_numeric(
            X[column],
            errors="coerce"
        )

    # --------------------------------------------------------
    # Clean invalid values
    # --------------------------------------------------------

    X = X.replace(
        [np.inf, -np.inf],
        np.nan
    )

    X = X.fillna(0)

    return X, y


# ============================================================
# EVALUATE MODEL
# ============================================================

def evaluate_model(
    model,
    model_name,
    X,
    y
):

    print("\n" + "-" * 60)

    print(
        f"MODEL: {model_name}"
    )

    print("-" * 60)

    # --------------------------------------------------------
    # Predictions
    # --------------------------------------------------------

    predictions = model.predict(X)

    # --------------------------------------------------------
    # Probabilities
    # --------------------------------------------------------

    if hasattr(model, "predict_proba"):

        probabilities = (
            model
            .predict_proba(X)[:, 1]
        )

    else:

        probabilities = None

    # --------------------------------------------------------
    # Metrics
    # --------------------------------------------------------

    accuracy = accuracy_score(
        y,
        predictions
    )

    precision = precision_score(
        y,
        predictions,
        zero_division=0
    )

    recall = recall_score(
        y,
        predictions,
        zero_division=0
    )

    f1 = f1_score(
        y,
        predictions,
        zero_division=0
    )

    if probabilities is not None:

        roc_auc = roc_auc_score(
            y,
            probabilities
        )

    else:

        roc_auc = None

    cm = confusion_matrix(
        y,
        predictions
    )

    # --------------------------------------------------------
    # Print
    # --------------------------------------------------------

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

    if roc_auc is not None:

        print(
            f"ROC-AUC  : {roc_auc:.4f}"
        )

    print("\nConfusion Matrix:")

    print(cm)

    print("\nClassification Report:")

    print(
        classification_report(
            y,
            predictions,
            zero_division=0
        )
    )

    return {
        "model": model_name,
        "accuracy": float(accuracy),
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(f1),
        "roc_auc": (
            float(roc_auc)
            if roc_auc is not None
            else None
        ),
        "confusion_matrix": cm.tolist()
    }


# ============================================================
# MAIN
# ============================================================

if __name__ == "__main__":

    print("=" * 60)
    print("CROSS-DATASET URL GENERALIZATION")
    print("=" * 60)

    # --------------------------------------------------------
    # Load Federated test set
    # --------------------------------------------------------

    data_path = (
        PROCESSED_DIR
        / "fed_url_features_test.parquet"
    )

    if not data_path.exists():

        raise FileNotFoundError(
            f"Federated feature dataset not found:\n"
            f"{data_path}"
        )

    df = pd.read_parquet(
        data_path
    )

    print(
        f"\nFederated test rows: "
        f"{len(df):,}"
    )

    print(
        f"Federated features: "
        f"{len(df.columns) - 1}"
    )

    # --------------------------------------------------------
    # Prepare features
    # --------------------------------------------------------

    X, y = prepare_data(df)

    print(
        f"\nFeature matrix: "
        f"{X.shape}"
    )

    print(
        f"Labels: "
        f"{y.value_counts().to_dict()}"
    )

    # --------------------------------------------------------
    # Load models
    # --------------------------------------------------------

    model_paths = {

        "Logistic Regression":
            MODEL_DIR
            / "url_logistic_regression.joblib",

        "Random Forest":
            MODEL_DIR
            / "url_random_forest.joblib",

        "XGBoost":
            MODEL_DIR
            / "url_xgboost.joblib"
    }

    results = []

    # --------------------------------------------------------
    # Evaluate each model
    # --------------------------------------------------------

    for model_name, model_path in model_paths.items():

        if not model_path.exists():

            print(
                f"\nWARNING: Model not found: "
                f"{model_path}"
            )

            continue

        print(
            f"\nLoading {model_name}..."
        )

        model = joblib.load(
            model_path
        )

        result = evaluate_model(
            model,
            model_name,
            X,
            y
        )

        results.append(
            result
        )

    # --------------------------------------------------------
    # Save results
    # --------------------------------------------------------

    output = (
        RESULT_DIR
        / "url_generalization_results.json"
    )

    with open(
        output,
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            results,
            file,
            indent=4
        )

    # --------------------------------------------------------
    # Final comparison
    # --------------------------------------------------------

    print("\n" + "=" * 60)
    print("GENERALIZATION RESULTS")
    print("=" * 60)

    for result in results:

        print(
            f"\n{result['model']}"
        )

        print(
            f"  Accuracy : "
            f"{result['accuracy']:.4f}"
        )

        print(
            f"  Precision: "
            f"{result['precision']:.4f}"
        )

        print(
            f"  Recall   : "
            f"{result['recall']:.4f}"
        )

        print(
            f"  F1       : "
            f"{result['f1']:.4f}"
        )

        print(
            f"  ROC-AUC  : "
            f"{result['roc_auc']:.4f}"
        )

    print(
        f"\nResults saved to:"
    )

    print(
        f"  {output}"
    )

    print("\nDone.")