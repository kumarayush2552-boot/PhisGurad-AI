from pathlib import Path
import json
import joblib
import numpy as np
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
    classification_report
)

from xgboost import XGBClassifier


# ============================================================
# PATHS
# ============================================================

BASE_DIR = Path(__file__).resolve().parents[2]

PROCESSED_DIR = BASE_DIR / "data" / "processed"
MODEL_DIR = BASE_DIR / "models"
RESULT_DIR = BASE_DIR / "ml" / "evaluation"

MODEL_DIR.mkdir(
    parents=True,
    exist_ok=True
)

RESULT_DIR.mkdir(
    parents=True,
    exist_ok=True
)


# ============================================================
# CONFIGURATION
# ============================================================

RANDOM_STATE = 42

TEST_SIZE = 0.20


# ============================================================
# LOAD DATA
# ============================================================

def load_phiusiil():

    print("\nLoading PhiUSIIL features...")

    path = (
        PROCESSED_DIR
        / "phiusiil_url_features.parquet"
    )

    if not path.exists():

        raise FileNotFoundError(
            f"Dataset not found: {path}"
        )

    df = pd.read_parquet(path)

    print(
        f"Rows: {len(df):,}"
    )

    print(
        f"Columns: {len(df.columns)}"
    )

    return df


# ============================================================
# PREPARE DATA
# ============================================================

def prepare_data(df):

    if "label" not in df.columns:

        raise ValueError(
            "Dataset must contain 'label'."
        )

    X = df.drop(
        columns=["label"]
    ).copy()

    y = df["label"].astype(int)

    # --------------------------------------------------------
    # Safety cleanup
    # --------------------------------------------------------

    X = X.replace(
        [np.inf, -np.inf],
        np.nan
    )

    X = X.fillna(0)

    # Ensure numeric matrix
    for column in X.columns:

        X[column] = pd.to_numeric(
            X[column],
            errors="coerce"
        )

    X = X.fillna(0)

    return X, y


# ============================================================
# EVALUATION
# ============================================================

def evaluate_model(
    model,
    X_test,
    y_test,
    model_name
):

    print(
        f"\n{'-' * 60}"
    )

    print(
        f"EVALUATING: {model_name}"
    )

    print(
        f"{'-' * 60}"
    )

    predictions = model.predict(
        X_test
    )

    # --------------------------------------------------------
    # Probability
    # --------------------------------------------------------

    if hasattr(model, "predict_proba"):

        probabilities = model.predict_proba(
            X_test
        )[:, 1]

    else:

        probabilities = None

    # --------------------------------------------------------
    # Metrics
    # --------------------------------------------------------

    accuracy = accuracy_score(
        y_test,
        predictions
    )

    precision = precision_score(
        y_test,
        predictions,
        zero_division=0
    )

    recall = recall_score(
        y_test,
        predictions,
        zero_division=0
    )

    f1 = f1_score(
        y_test,
        predictions,
        zero_division=0
    )

    if probabilities is not None:

        roc_auc = roc_auc_score(
            y_test,
            probabilities
        )

    else:

        roc_auc = None

    cm = confusion_matrix(
        y_test,
        predictions
    )

    # --------------------------------------------------------
    # Print results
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
            y_test,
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
# TRAIN LOGISTIC REGRESSION
# ============================================================

def train_logistic_regression(
    X_train,
    X_test,
    y_train,
    y_test
):

    print(
        "\nTraining Logistic Regression..."
    )

    model = Pipeline(
        [
            (
                "scaler",
                StandardScaler()
            ),
            (
                "classifier",
                LogisticRegression(
                    max_iter=1000,
                    random_state=RANDOM_STATE,
                    n_jobs=-1
                )
            )
        ]
    )

    model.fit(
        X_train,
        y_train
    )

    results = evaluate_model(
        model,
        X_test,
        y_test,
        "Logistic Regression"
    )

    output = (
        MODEL_DIR
        / "url_logistic_regression.joblib"
    )

    joblib.dump(
        model,
        output
    )

    print(
        f"Saved model: {output}"
    )

    return results


# ============================================================
# TRAIN RANDOM FOREST
# ============================================================

def train_random_forest(
    X_train,
    X_test,
    y_train,
    y_test
):

    print(
        "\nTraining Random Forest..."
    )

    model = RandomForestClassifier(
        n_estimators=200,
        max_depth=None,
        min_samples_split=2,
        min_samples_leaf=1,
        random_state=RANDOM_STATE,
        n_jobs=-1
    )

    model.fit(
        X_train,
        y_train
    )

    results = evaluate_model(
        model,
        X_test,
        y_test,
        "Random Forest"
    )

    output = (
        MODEL_DIR
        / "url_random_forest.joblib"
    )

    joblib.dump(
        model,
        output
    )

    print(
        f"Saved model: {output}"
    )

    return results


# ============================================================
# TRAIN XGBOOST
# ============================================================

def train_xgboost(
    X_train,
    X_test,
    y_train,
    y_test
):

    print(
        "\nTraining XGBoost..."
    )

    model = XGBClassifier(
        n_estimators=300,
        max_depth=8,
        learning_rate=0.1,
        subsample=0.8,
        colsample_bytree=0.8,
        objective="binary:logistic",
        eval_metric="logloss",
        random_state=RANDOM_STATE,
        n_jobs=-1
    )

    model.fit(
        X_train,
        y_train
    )

    results = evaluate_model(
        model,
        X_test,
        y_test,
        "XGBoost"
    )

    output = (
        MODEL_DIR
        / "url_xgboost.joblib"
    )

    joblib.dump(
        model,
        output
    )

    print(
        f"Saved model: {output}"
    )

    return results


# ============================================================
# SAVE RESULTS
# ============================================================

def save_results(results):

    output = (
        RESULT_DIR
        / "url_model_results.json"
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

    print(
        f"\nResults saved: {output}"
    )


# ============================================================
# MAIN
# ============================================================

if __name__ == "__main__":

    print("=" * 60)
    print("PHISHING DETECTION - URL MODEL TRAINING")
    print("=" * 60)

    # --------------------------------------------------------
    # Load
    # --------------------------------------------------------

    df = load_phiusiil()

    # --------------------------------------------------------
    # Prepare
    # --------------------------------------------------------

    X, y = prepare_data(df)

    print(
        f"\nFeature matrix: {X.shape}"
    )

    print(
        f"Labels: {y.value_counts().to_dict()}"
    )

    # --------------------------------------------------------
    # Train / validation split
    # --------------------------------------------------------

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=y
    )

    print(
        f"\nTraining samples  : {len(X_train):,}"
    )

    print(
        f"Validation samples: {len(X_test):,}"
    )

    # --------------------------------------------------------
    # Train models
    # --------------------------------------------------------

    results = []

    results.append(
        train_logistic_regression(
            X_train,
            X_test,
            y_train,
            y_test
        )
    )

    results.append(
        train_random_forest(
            X_train,
            X_test,
            y_train,
            y_test
        )
    )

    results.append(
        train_xgboost(
            X_train,
            X_test,
            y_train,
            y_test
        )
    )

    # --------------------------------------------------------
    # Save results
    # --------------------------------------------------------

    save_results(
        results
    )

    # --------------------------------------------------------
    # Final summary
    # --------------------------------------------------------

    print("\n" + "=" * 60)
    print("URL MODEL TRAINING COMPLETED")
    print("=" * 60)

    print("\nModel comparison:")

    for result in results:

        print(
            f"\n{result['model']}"
        )

        print(
            f"  Accuracy : {result['accuracy']:.4f}"
        )

        print(
            f"  Precision: {result['precision']:.4f}"
        )

        print(
            f"  Recall   : {result['recall']:.4f}"
        )

        print(
            f"  F1       : {result['f1']:.4f}"
        )

        print(
            f"  ROC-AUC  : {result['roc_auc']:.4f}"
        )

    print("\nModels saved in:")

    print(
        f"  {MODEL_DIR}"
    )

    print("\nDone.")