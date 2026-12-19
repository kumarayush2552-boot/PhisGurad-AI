from pathlib import Path
import json

import numpy as np
import pandas as pd


# ============================================================
# PATHS
# ============================================================

ROOT = Path(__file__).resolve().parents[2]

PROCESSED = ROOT / "data" / "processed"
OUTPUT_DIR = ROOT / "ml" / "evaluation"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# ============================================================
# DATASETS
# ============================================================

URL_DATASETS = {
    "PhiUSIIL": PROCESSED / "phiusiil_url_features.parquet",
    "Federated_Train": PROCESSED / "fed_url_features_train.parquet",
    "Federated_Test": PROCESSED / "fed_url_features_test.parquet",
}

EMAIL_DATASETS = {
    "Champa": PROCESSED / "champa_email_features.parquet",
    "MeAJOR": PROCESSED / "meajor_email_features.parquet",
}


# ============================================================
# HELPERS
# ============================================================

def load_dataset(path):
    if not path.exists():
        raise FileNotFoundError(f"File not found: {path}")

    return pd.read_parquet(path)


def numeric_columns(df):
    return df.select_dtypes(include=[np.number]).columns.tolist()


def feature_statistics(df, dataset_name):
    rows = []

    for column in numeric_columns(df):
        values = pd.to_numeric(df[column], errors="coerce")

        rows.append({
            "dataset": dataset_name,
            "feature": column,
            "count": int(values.notna().sum()),
            "missing": int(values.isna().sum()),
            "missing_pct": float(values.isna().mean() * 100),
            "mean": float(values.mean()),
            "std": float(values.std()),
            "min": float(values.min()),
            "q25": float(values.quantile(0.25)),
            "median": float(values.median()),
            "q75": float(values.quantile(0.75)),
            "max": float(values.max()),
        })

    return pd.DataFrame(rows)


def compare_features(df_a, name_a, df_b, name_b):
    common = sorted(
        set(numeric_columns(df_a))
        & set(numeric_columns(df_b))
    )

    rows = []

    for feature in common:
        a = pd.to_numeric(df_a[feature], errors="coerce").dropna()
        b = pd.to_numeric(df_b[feature], errors="coerce").dropna()

        if len(a) == 0 or len(b) == 0:
            continue

        mean_a = a.mean()
        mean_b = b.mean()

        std_a = a.std()
        std_b = b.std()

        # Standardized mean difference
        pooled_std = np.sqrt(
            ((std_a ** 2) + (std_b ** 2)) / 2
        )

        if pooled_std == 0:
            standardized_difference = 0.0
        else:
            standardized_difference = abs(
                mean_a - mean_b
            ) / pooled_std

        # Relative mean difference
        denominator = abs(mean_a) + 1e-8
        relative_difference = abs(
            mean_a - mean_b
        ) / denominator

        rows.append({
            "feature": feature,
            f"{name_a}_mean": float(mean_a),
            f"{name_b}_mean": float(mean_b),
            f"{name_a}_std": float(std_a),
            f"{name_b}_std": float(std_b),
            "standardized_mean_difference": float(
                standardized_difference
            ),
            "relative_mean_difference": float(
                relative_difference
            ),
        })

    result = pd.DataFrame(rows)

    if not result.empty:
        result = result.sort_values(
            "standardized_mean_difference",
            ascending=False
        )

    return result


def label_distribution(df, dataset_name):
    # Try common label names
    possible_labels = [
        "label",
        "Label",
        "Result",
        "result",
        "target",
        "Target",
    ]

    label_column = None

    for column in possible_labels:
        if column in df.columns:
            label_column = column
            break

    if label_column is None:
        return pd.DataFrame()

    counts = df[label_column].value_counts(dropna=False)

    total = len(df)

    rows = []

    for label, count in counts.items():
        rows.append({
            "dataset": dataset_name,
            "label_column": label_column,
            "label": label,
            "count": int(count),
            "percentage": float(count / total * 100),
        })

    return pd.DataFrame(rows)


# ============================================================
# EMAIL TEXT STATISTICS
# ============================================================

def email_text_statistics(df, dataset_name):
    result = pd.DataFrame(index=df.index)

    subject = (
        df["subject"].fillna("").astype(str)
        if "subject" in df.columns
        else pd.Series("", index=df.index)
    )

    body = (
        df["body"].fillna("").astype(str)
        if "body" in df.columns
        else pd.Series("", index=df.index)
    )

    sender = (
        df["sender"].fillna("").astype(str)
        if "sender" in df.columns
        else pd.Series("", index=df.index)
    )

    result["subject_length"] = subject.str.len()
    result["body_length"] = body.str.len()

    result["subject_words"] = subject.str.split().str.len()
    result["body_words"] = body.str.split().str.len()

    result["body_lines"] = body.str.count(r"\n") + 1

    result["body_urls"] = body.str.count(
        r"https?://|www\."
    )

    result["body_digits"] = body.str.count(r"\d")

    result["body_uppercase"] = body.str.count(r"[A-Z]")

    result["body_special_chars"] = body.str.count(
        r"[^a-zA-Z0-9\s]"
    )

    result["sender_length"] = sender.str.len()

    result["dataset"] = dataset_name

    return result


def summarize_text_statistics(df, dataset_name):
    stats = email_text_statistics(df, dataset_name)

    numeric = stats.select_dtypes(include=[np.number])

    rows = []

    for column in numeric.columns:
        values = numeric[column]

        rows.append({
            "dataset": dataset_name,
            "feature": column,
            "mean": float(values.mean()),
            "std": float(values.std()),
            "median": float(values.median()),
            "q25": float(values.quantile(0.25)),
            "q75": float(values.quantile(0.75)),
            "missing": int(values.isna().sum()),
        })

    return pd.DataFrame(rows)


# ============================================================
# URL ANALYSIS
# ============================================================

def analyze_urls():
    print("\n" + "=" * 70)
    print("URL DOMAIN-SHIFT ANALYSIS")
    print("=" * 70)

    datasets = {}

    for name, path in URL_DATASETS.items():
        print(f"\nLoading {name}...")
        df = load_dataset(path)
        datasets[name] = df

        print(f"{name}: {df.shape}")

    # --------------------------------------------------------
    # Basic statistics
    # --------------------------------------------------------

    all_stats = []

    for name, df in datasets.items():
        stats = feature_statistics(df, name)
        all_stats.append(stats)

    all_stats = pd.concat(all_stats, ignore_index=True)

    all_stats_path = OUTPUT_DIR / "url_feature_statistics.csv"
    all_stats.to_csv(all_stats_path, index=False)

    print(f"\nSaved: {all_stats_path}")

    # --------------------------------------------------------
    # Label distributions
    # --------------------------------------------------------

    label_stats = []

    for name, df in datasets.items():
        stats = label_distribution(df, name)

        if not stats.empty:
            label_stats.append(stats)

    if label_stats:
        label_stats = pd.concat(
            label_stats,
            ignore_index=True
        )

        label_path = OUTPUT_DIR / "url_label_distribution.csv"
        label_stats.to_csv(label_path, index=False)

        print(f"Saved: {label_path}")

    # --------------------------------------------------------
    # PhiUSIIL vs Federated
    # --------------------------------------------------------

    comparisons = []

    pairs = [
        (
            "PhiUSIIL",
            "Federated_Train"
        ),
        (
            "PhiUSIIL",
            "Federated_Test"
        ),
    ]

    for name_a, name_b in pairs:

        comparison = compare_features(
            datasets[name_a],
            name_a,
            datasets[name_b],
            name_b,
        )

        comparison["comparison"] = (
            f"{name_a}_vs_{name_b}"
        )

        comparisons.append(comparison)

    comparisons = pd.concat(
        comparisons,
        ignore_index=True
    )

    comparison_path = (
        OUTPUT_DIR / "url_domain_shift_comparison.csv"
    )

    comparisons.to_csv(
        comparison_path,
        index=False
    )

    print(f"Saved: {comparison_path}")

    # --------------------------------------------------------
    # Print top shifted features
    # --------------------------------------------------------

    print("\nTop URL feature shifts:")

    for comparison_name in comparisons["comparison"].unique():

        print("\n" + comparison_name)

        temp = comparisons[
            comparisons["comparison"] == comparison_name
        ].head(10)

        for _, row in temp.iterrows():
            print(
                f"{row['feature']}: "
                f"{row['standardized_mean_difference']:.4f}"
            )

    return datasets


# ============================================================
# EMAIL ANALYSIS
# ============================================================

def analyze_emails():
    print("\n" + "=" * 70)
    print("EMAIL DOMAIN-SHIFT ANALYSIS")
    print("=" * 70)

    datasets = {}

    for name, path in EMAIL_DATASETS.items():
        print(f"\nLoading {name}...")

        df = load_dataset(path)

        datasets[name] = df

        print(f"{name}: {df.shape}")

    # --------------------------------------------------------
    # Feature statistics
    # --------------------------------------------------------

    all_stats = []

    for name, df in datasets.items():
        stats = feature_statistics(df, name)
        all_stats.append(stats)

    all_stats = pd.concat(
        all_stats,
        ignore_index=True
    )

    stats_path = (
        OUTPUT_DIR / "email_feature_statistics.csv"
    )

    all_stats.to_csv(
        stats_path,
        index=False
    )

    print(f"\nSaved: {stats_path}")

    # --------------------------------------------------------
    # Label distributions
    # --------------------------------------------------------

    label_stats = []

    for name, df in datasets.items():
        stats = label_distribution(df, name)

        if not stats.empty:
            label_stats.append(stats)

    if label_stats:
        label_stats = pd.concat(
            label_stats,
            ignore_index=True
        )

        label_path = (
            OUTPUT_DIR / "email_label_distribution.csv"
        )

        label_stats.to_csv(
            label_path,
            index=False
        )

        print(f"Saved: {label_path}")

    # --------------------------------------------------------
    # Champa vs MeAJOR metadata comparison
    # --------------------------------------------------------

    comparison = compare_features(
        datasets["Champa"],
        "Champa",
        datasets["MeAJOR"],
        "MeAJOR",
    )

    comparison_path = (
        OUTPUT_DIR / "email_domain_shift_comparison.csv"
    )

    comparison.to_csv(
        comparison_path,
        index=False
    )

    print(f"Saved: {comparison_path}")

    # --------------------------------------------------------
    # Text statistics
    # --------------------------------------------------------

    text_stats = []

    for name, df in datasets.items():
        stats = summarize_text_statistics(
            df,
            name
        )

        text_stats.append(stats)

    text_stats = pd.concat(
        text_stats,
        ignore_index=True
    )

    text_path = (
        OUTPUT_DIR / "email_text_statistics.csv"
    )

    text_stats.to_csv(
        text_path,
        index=False
    )

    print(f"Saved: {text_path}")

    # --------------------------------------------------------
    # Print top shifted features
    # --------------------------------------------------------

    print("\nTop email feature shifts:")

    for _, row in comparison.head(15).iterrows():
        print(
            f"{row['feature']}: "
            f"{row['standardized_mean_difference']:.4f}"
        )

    return datasets


# ============================================================
# MAIN
# ============================================================

def main():

    print("\n" + "=" * 70)
    print("PHISHING DETECTION DOMAIN-SHIFT ANALYSIS")
    print("=" * 70)

    print(f"\nProject root: {ROOT}")
    print(f"Processed data: {PROCESSED}")

    # URL
    analyze_urls()

    # Email
    analyze_emails()

    print("\n" + "=" * 70)
    print("DOMAIN-SHIFT ANALYSIS COMPLETE")
    print("=" * 70)

    print("\nGenerated files:")

    for file in sorted(OUTPUT_DIR.glob("*domain_shift*.csv")):
        print(f"  {file.name}")

    print("\nOther generated analysis files:")

    for file in sorted(OUTPUT_DIR.glob("*statistics*.csv")):
        print(f"  {file.name}")

    print("\nYou can now inspect the CSV files in:")
    print(OUTPUT_DIR)


if __name__ == "__main__":
    main()