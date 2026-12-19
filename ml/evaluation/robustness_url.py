"""
URL Robustness Evaluation

Offline robustness testing for phishing URL detection models.

The script:
1. Loads the original Federated test URLs.
2. Extracts the existing 37 URL features.
3. Evaluates the trained models on the original URLs.
4. Applies offline/synthetic URL transformations.
5. Re-extracts the same 37 URL features.
6. Evaluates the models again.
7. Measures accuracy drop and prediction changes.

IMPORTANT:
No URLs are visited or opened.
All transformations are performed locally as strings.
"""

import sys
from pathlib import Path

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
)


# ============================================================
# PROJECT ROOT
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


# ============================================================
# IMPORT EXISTING URL FEATURE EXTRACTOR
# ============================================================

from ml.features.url_features import extract_url_features


# ============================================================
# PATHS
# ============================================================

DATA_PATH = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "fed_urls_test.parquet"
)

MODELS_DIR = PROJECT_ROOT / "models"

RESULTS_DIR = (
    PROJECT_ROOT
    / "ml"
    / "evaluation"
)

RESULTS_PATH = (
    RESULTS_DIR
    / "url_robustness_results.csv"
)


# ============================================================
# MODEL PATHS
# ============================================================

MODEL_PATHS = {
    "Logistic Regression":
        MODELS_DIR / "url_logistic_regression.joblib",

    "Random Forest":
        MODELS_DIR / "url_random_forest.joblib",

    "XGBoost":
        MODELS_DIR / "url_xgboost.joblib",
}


# ============================================================
# URL TRANSFORMATIONS
# ============================================================

def case_modification(url):
    """
    Change the case of alphabetic characters.
    """

    if not isinstance(url, str):
        return url

    result = []

    for i, char in enumerate(url):

        if char.isalpha():

            if i % 2 == 0:
                result.append(char.upper())
            else:
                result.append(char.lower())

        else:
            result.append(char)

    return "".join(result)


def percent_encoding(url):
    """
    Apply simple percent encoding to selected URL characters.
    """

    if not isinstance(url, str):
        return url

    replacements = {
        "/": "%2F",
        ":": "%3A",
        "?": "%3F",
        "=": "%3D",
        "&": "%26",
    }

    result = url

    for original, encoded in replacements.items():
        result = result.replace(
            original,
            encoded
        )

    return result


def query_modification(url):
    """
    Add a synthetic query parameter.
    """

    if not isinstance(url, str):
        return url

    if "?" in url:
        return url + "&ref=12345"

    return url + "?ref=12345"


def path_modification(url):
    """
    Add a synthetic path component.
    """

    if not isinstance(url, str):
        return url

    if "?" in url:

        base, query = url.split(
            "?",
            1
        )

        if base.endswith("/"):
            modified_base = base + "verify"
        else:
            modified_base = base + "/verify"

        return (
            modified_base
            + "?"
            + query
        )

    if url.endswith("/"):
        return url + "verify"

    return url + "/verify"


def character_substitution(url):
    """
    Perform a small synthetic character substitution.
    """

    if not isinstance(url, str):
        return url

    replacements = {
        "a": "@",
        "e": "3",
        "i": "1",
        "o": "0",
    }

    result = []

    substitution_count = 0

    for char in url:

        lower_char = char.lower()

        if (
            lower_char in replacements
            and substitution_count < 3
        ):

            replacement = replacements[
                lower_char
            ]

            result.append(
                replacement
            )

            substitution_count += 1

        else:

            result.append(char)

    return "".join(result)


# ============================================================
# TRANSFORMATIONS
# ============================================================

TRANSFORMATIONS = {

    "case_modification":
        case_modification,

    "percent_encoding":
        percent_encoding,

    "query_modification":
        query_modification,

    "path_modification":
        path_modification,

    "character_substitution":
        character_substitution,
}


# ============================================================
# FEATURE EXTRACTION
# ============================================================

def build_url_features(urls):
    """
    Convert URLs into the SAME feature representation
    used during model training.

    The existing extract_url_features() function expects
    a DataFrame containing a column named 'url'.
    """

    url_df = pd.DataFrame({
        "url": urls
    })

    print(
        f"  Extracting features from "
        f"{len(url_df):,} URLs..."
    )

    features = extract_url_features(
        url_df
    )

    if not isinstance(features, pd.DataFrame):

        raise TypeError(
            "extract_url_features() did not "
            "return a pandas DataFrame."
        )

    # Replace infinity values
    features = features.replace(
        [np.inf, -np.inf],
        np.nan
    )

    # Replace missing values
    features = features.fillna(0)

    return features


# ============================================================
# GET MODEL EXPECTED FEATURES
# ============================================================

def get_expected_features(model):
    """
    Find the feature names expected by the trained model.
    """

    # Direct estimator
    if hasattr(
        model,
        "feature_names_in_"
    ):

        return list(
            model.feature_names_in_
        )

    # Pipeline
    if hasattr(model, "steps"):

        for _, step in model.steps:

            if hasattr(
                step,
                "feature_names_in_"
            ):

                return list(
                    step.feature_names_in_
                )

    return None


# ============================================================
# PREPARE FEATURES
# ============================================================

def prepare_features(
    features,
    model
):
    """
    Make sure the extracted feature DataFrame
    exactly matches the trained model's features.
    """

    expected = get_expected_features(
        model
    )

    if expected is None:

        print(
            "  WARNING: Model feature names "
            "could not be determined."
        )

        return features

    # --------------------------------------------------------
    # Remove non-feature columns
    # --------------------------------------------------------

    prepared = features.copy()

    # --------------------------------------------------------
    # Add missing expected features
    # --------------------------------------------------------

    for column in expected:

        if column not in prepared.columns:

            prepared[column] = 0.0

    # --------------------------------------------------------
    # Select only expected features
    # --------------------------------------------------------

    prepared = prepared[
        expected
    ]

    return prepared


# ============================================================
# MODEL EVALUATION
# ============================================================

def evaluate_model(
    model,
    X,
    y
):
    """
    Evaluate a trained model.
    """

    predictions = model.predict(X)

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

    # --------------------------------------------------------
    # ROC-AUC
    # --------------------------------------------------------

    roc_auc = np.nan

    try:

        if hasattr(
            model,
            "predict_proba"
        ):

            probabilities = (
                model
                .predict_proba(X)
                [:, 1]
            )

            roc_auc = roc_auc_score(
                y,
                probabilities
            )

        elif hasattr(
            model,
            "decision_function"
        ):

            scores = (
                model
                .decision_function(X)
            )

            roc_auc = roc_auc_score(
                y,
                scores
            )

    except Exception:

        roc_auc = np.nan

    cm = confusion_matrix(
        y,
        predictions
    )

    return {
        "accuracy": accuracy,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "roc_auc": roc_auc,
        "confusion_matrix": cm,
        "predictions": predictions,
    }


# ============================================================
# PRINT RESULTS
# ============================================================

def print_result(
    model_name,
    result
):

    print()
    print(model_name)
    print("-" * len(model_name))

    print(
        f"Accuracy : "
        f"{result['accuracy']:.4f}"
    )

    print(
        f"Precision: "
        f"{result['precision']:.4f}"
    )

    print(
        f"Recall   : "
        f"{result['recall']:.4f}"
    )

    print(
        f"F1       : "
        f"{result['f1']:.4f}"
    )

    if not np.isnan(
        result["roc_auc"]
    ):

        print(
            f"ROC-AUC  : "
            f"{result['roc_auc']:.4f}"
        )

    print(
        "Confusion Matrix:"
    )

    print(
        result["confusion_matrix"]
    )


# ============================================================
# MAIN
# ============================================================

def main():

    print()
    print("=" * 70)
    print("URL ROBUSTNESS EVALUATION")
    print("=" * 70)
    print()

    # ========================================================
    # LOAD DATA
    # ========================================================

    print(
        "Loading Federated test dataset..."
    )

    if not DATA_PATH.exists():

        raise FileNotFoundError(
            f"Dataset not found:\n{DATA_PATH}"
        )

    df = pd.read_parquet(
        DATA_PATH
    )

    print(
        f"Dataset shape: {df.shape}"
    )

    # --------------------------------------------------------
    # Validate columns
    # --------------------------------------------------------

    if "url" not in df.columns:

        raise ValueError(
            "The dataset does not contain "
            "the 'url' column."
        )

    if "label" not in df.columns:

        raise ValueError(
            "The dataset does not contain "
            "the 'label' column."
        )

    # --------------------------------------------------------
    # Remove missing data
    # --------------------------------------------------------

    df = df[
        df["url"].notna()
        &
        df["label"].notna()
    ].copy()

    df["url"] = (
        df["url"]
        .astype(str)
    )

    df["label"] = (
        df["label"]
        .astype(int)
    )

    print(
        f"Usable test samples: "
        f"{len(df):,}"
    )

    urls = df[
        "url"
    ].tolist()

    y = df[
        "label"
    ].to_numpy()

    # ========================================================
    # LOAD MODELS
    # ========================================================

    print()
    print(
        "Loading trained models..."
    )

    models = {}

    for (
        model_name,
        model_path
    ) in MODEL_PATHS.items():

        if not model_path.exists():

            print()
            print(
                f"WARNING: Model not found:"
            )

            print(
                model_path
            )

            continue

        print(
            f"  Loading {model_name}..."
        )

        models[
            model_name
        ] = joblib.load(
            model_path
        )

    if not models:

        raise FileNotFoundError(
            "No trained URL models found."
        )

    print(
        f"Loaded {len(models)} model(s)."
    )

    # ========================================================
    # BASELINE FEATURES
    # ========================================================

    print()
    print(
        "Extracting baseline URL features..."
    )

    baseline_features = (
        build_url_features(
            urls
        )
    )

    print(
        f"Baseline feature shape: "
        f"{baseline_features.shape}"
    )

    print(
        f"Baseline feature columns: "
        f"{len(baseline_features.columns)}"
    )

    print()

    print(
        baseline_features.columns.tolist()
    )

    # ========================================================
    # BASELINE RESULTS
    # ========================================================

    print()
    print("=" * 70)
    print("BASELINE RESULTS")
    print("=" * 70)

    baseline_results = {}

    for (
        model_name,
        model
    ) in models.items():

        X_baseline = (
            prepare_features(
                baseline_features,
                model
            )
        )

        print(
            f"\n{model_name} "
            f"input shape: "
            f"{X_baseline.shape}"
        )

        result = evaluate_model(
            model,
            X_baseline,
            y
        )

        baseline_results[
            model_name
        ] = result

        print_result(
            model_name,
            result
        )

    # ========================================================
    # ROBUSTNESS TESTING
    # ========================================================

    all_results = []

    for (
        transformation_name,
        transformation_function
    ) in TRANSFORMATIONS.items():

        print()
        print("=" * 70)

        print(
            f"TRANSFORMATION: "
            f"{transformation_name}"
        )

        print("=" * 70)

        # ----------------------------------------------------
        # Transform URLs
        # ----------------------------------------------------

        print(
            "Applying offline transformation..."
        )

        transformed_urls = [
            transformation_function(url)
            for url in urls
        ]

        # ----------------------------------------------------
        # Feature extraction
        # ----------------------------------------------------

        print(
            "Extracting transformed URL features..."
        )

        transformed_features = (
            build_url_features(
                transformed_urls
            )
        )

        print(
            f"Transformed feature shape: "
            f"{transformed_features.shape}"
        )

        # ----------------------------------------------------
        # Evaluate models
        # ----------------------------------------------------

        for (
            model_name,
            model
        ) in models.items():

            X_transformed = (
                prepare_features(
                    transformed_features,
                    model
                )
            )

            result = evaluate_model(
                model,
                X_transformed,
                y
            )

            baseline = (
                baseline_results[
                    model_name
                ]
            )

            baseline_accuracy = (
                baseline["accuracy"]
            )

            robust_accuracy = (
                result["accuracy"]
            )

            accuracy_drop = (
                baseline_accuracy
                - robust_accuracy
            )

            # ------------------------------------------------
            # Prediction changes
            # ------------------------------------------------

            baseline_predictions = (
                baseline["predictions"]
            )

            transformed_predictions = (
                result["predictions"]
            )

            prediction_flip_percentage = (
                np.mean(
                    baseline_predictions
                    != transformed_predictions
                )
                * 100
            )

            row = {

                "model":
                    model_name,

                "transformation":
                    transformation_name,

                "baseline_accuracy":
                    baseline_accuracy,

                "robust_accuracy":
                    robust_accuracy,

                "accuracy_drop":
                    accuracy_drop,

                "precision":
                    result["precision"],

                "recall":
                    result["recall"],

                "f1":
                    result["f1"],

                "roc_auc":
                    result["roc_auc"],

                "prediction_flip_percentage":
                    prediction_flip_percentage,
            }

            all_results.append(
                row
            )

            print()
            print(
                model_name
            )

            print(
                f"  Baseline Accuracy : "
                f"{baseline_accuracy:.4f}"
            )

            print(
                f"  Robust Accuracy   : "
                f"{robust_accuracy:.4f}"
            )

            print(
                f"  Accuracy Drop     : "
                f"{accuracy_drop:.4f}"
            )

            print(
                f"  Precision         : "
                f"{result['precision']:.4f}"
            )

            print(
                f"  Recall            : "
                f"{result['recall']:.4f}"
            )

            print(
                f"  F1                : "
                f"{result['f1']:.4f}"
            )

            if not np.isnan(
                result["roc_auc"]
            ):

                print(
                    f"  ROC-AUC           : "
                    f"{result['roc_auc']:.4f}"
                )

            print(
                f"  Prediction Flips  : "
                f"{prediction_flip_percentage:.2f}%"
            )

    # ========================================================
    # SAVE RESULTS
    # ========================================================

    results_df = pd.DataFrame(
        all_results
    )

    RESULTS_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    results_df.to_csv(
        RESULTS_PATH,
        index=False
    )

    # ========================================================
    # SUMMARY
    # ========================================================

    print()
    print("=" * 70)
    print("ROBUSTNESS SUMMARY")
    print("=" * 70)

    if not results_df.empty:

        summary = (
            results_df
            .groupby("model")
            .agg(

                average_accuracy_drop=(
                    "accuracy_drop",
                    "mean"
                ),

                average_prediction_flip=(
                    "prediction_flip_percentage",
                    "mean"
                ),

                minimum_robust_accuracy=(
                    "robust_accuracy",
                    "min"
                ),
            )
            .reset_index()
        )

        print()

        print(
            summary.to_string(
                index=False
            )
        )

    # ========================================================
    # COMPLETE
    # ========================================================

    print()
    print("=" * 70)
    print(
        "ROBUSTNESS EVALUATION COMPLETE"
    )
    print("=" * 70)

    print()
    print(
        "Results saved to:"
    )

    print(
        RESULTS_PATH
    )

    print()


# ============================================================
# ENTRY POINT
# ============================================================

if __name__ == "__main__":
    main()