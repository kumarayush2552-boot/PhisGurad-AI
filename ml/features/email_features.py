from pathlib import Path
import pandas as pd
import numpy as np


# ============================================================
# PATHS
# ============================================================

BASE_DIR = Path(__file__).resolve().parents[2]

PROCESSED_DIR = BASE_DIR / "data" / "processed"


# ============================================================
# TEXT COLUMNS
# ============================================================

TEXT_COLUMNS = [
    "subject",
    "body"
]


# ============================================================
# EMAIL FEATURE EXTRACTION
# ============================================================

def extract_email_features(df):
    """
    Extract numerical metadata features from emails.

    Text itself will later be represented using TF-IDF
    during model preparation.
    """

    result = pd.DataFrame(index=df.index)

    # --------------------------------------------------------
    # Subject
    # --------------------------------------------------------

    if "subject" in df.columns:

        subject = (
            df["subject"]
            .fillna("")
            .astype(str)
        )

    else:

        subject = pd.Series(
            "",
            index=df.index
        )

    # --------------------------------------------------------
    # Body
    # --------------------------------------------------------

    if "body" in df.columns:

        body = (
            df["body"]
            .fillna("")
            .astype(str)
        )

    else:

        body = pd.Series(
            "",
            index=df.index
        )

    # --------------------------------------------------------
    # Basic text lengths
    # --------------------------------------------------------

    result["subject_length"] = (
        subject.str.len()
    )

    result["body_length"] = (
        body.str.len()
    )

    result["subject_word_count"] = (
        subject.str.split().str.len()
    )

    result["body_word_count"] = (
        body.str.split().str.len()
    )

    # --------------------------------------------------------
    # Character counts
    # --------------------------------------------------------

    result["body_digit_count"] = body.apply(
        lambda x: sum(c.isdigit() for c in x)
    )

    result["body_uppercase_count"] = body.apply(
        lambda x: sum(c.isupper() for c in x)
    )

    result["body_special_char_count"] = body.apply(
        lambda x: sum(
            not c.isalnum() and not c.isspace()
            for c in x
        )
    )

    result["body_exclamation_count"] = (
        body.str.count("!")
    )

    result["body_question_count"] = (
        body.str.count(r"\?")
    )

    # --------------------------------------------------------
    # Ratios
    # --------------------------------------------------------

    result["body_digit_ratio"] = (
        result["body_digit_count"]
        / result["body_length"].replace(0, 1)
    )

    result["body_uppercase_ratio"] = (
        result["body_uppercase_count"]
        / result["body_length"].replace(0, 1)
    )

    # --------------------------------------------------------
    # URL-related features
    # --------------------------------------------------------

    result["body_url_count"] = body.str.lower().str.count(
        r"https?://|www\.",
        flags=0
    )

    result["has_url"] = (
        result["body_url_count"] > 0
    ).astype(int)

    # --------------------------------------------------------
    # HTML indicators
    # --------------------------------------------------------

    lower_body = body.str.lower()

    result["has_html"] = (
        lower_body.str.contains(
            r"<html|<body|<div|<table|<a\s",
            regex=True,
            na=False
        )
    ).astype(int)

    result["has_script"] = (
        lower_body.str.contains(
            r"<script",
            regex=True,
            na=False
        )
    ).astype(int)

    result["has_form"] = (
        lower_body.str.contains(
            r"<form",
            regex=True,
            na=False
        )
    ).astype(int)

    # --------------------------------------------------------
    # Suspicious language indicators
    # --------------------------------------------------------

    suspicious_terms = [
        "urgent",
        "verify",
        "verification",
        "account",
        "password",
        "login",
        "signin",
        "security",
        "suspended",
        "suspension",
        "confirm",
        "confirmation",
        "click here",
        "update your",
        "payment",
        "billing",
        "bank",
        "wallet",
        "invoice",
        "limited time",
        "action required",
        "reset"
    ]

    for term in suspicious_terms:

        column_name = (
            "term_"
            + term.replace(" ", "_")
        )

        result[column_name] = (
            lower_body
            .str.contains(
                term,
                regex=False,
                na=False
            )
            .astype(int)
        )

    # --------------------------------------------------------
    # Sender information
    # --------------------------------------------------------

    if "sender" in df.columns:

        sender = (
            df["sender"]
            .fillna("")
            .astype(str)
            .str.lower()
        )

        result["sender_length"] = (
            sender.str.len()
        )

        result["sender_has_at"] = (
            sender.str.contains(
                "@",
                regex=False
            )
            .astype(int)
        )

        result["sender_digit_count"] = sender.apply(
            lambda x: sum(
                c.isdigit()
                for c in x
            )
        )

    else:

        result["sender_length"] = 0
        result["sender_has_at"] = 0
        result["sender_digit_count"] = 0

    # --------------------------------------------------------
    # Attachments
    # --------------------------------------------------------

    if "attachment_count" in df.columns:

        result["attachment_count"] = pd.to_numeric(
            df["attachment_count"],
            errors="coerce"
        ).fillna(0)

    else:

        result["attachment_count"] = 0

    if "has_attachments" in df.columns:

        result["has_attachments"] = pd.to_numeric(
            df["has_attachments"],
            errors="coerce"
        ).fillna(0)

    else:

        result["has_attachments"] = (
            result["attachment_count"] > 0
        ).astype(int)

    # --------------------------------------------------------
    # Existing URL metadata if available
    # --------------------------------------------------------

    for column in [
        "url_count",
        "url_length_max",
        "url_length_avg",
        "url_subdom_max",
        "url_subdom_avg"
    ]:

        if column in df.columns:

            result[column] = pd.to_numeric(
                df[column],
                errors="coerce"
            ).fillna(0)

    # --------------------------------------------------------
    # Final cleaning
    # --------------------------------------------------------

    result = result.replace(
        [np.inf, -np.inf],
        0
    )

    result = result.fillna(0)

    result = result.astype(float)

    return result


# ============================================================
# CHAMPA
# ============================================================

def process_champa():

    print("\n[1/2] Feature engineering Champa emails...")

    path = (
        PROCESSED_DIR
        / "champa_emails.parquet"
    )

    df = pd.read_parquet(path)

    print(
        f"    Rows: {len(df):,}"
    )

    X = extract_email_features(df)

    y = pd.to_numeric(
        df["label"],
        errors="coerce"
    ).astype(int)

    features = X.copy()

    features["label"] = y.values

    output = (
        PROCESSED_DIR
        / "champa_email_features.parquet"
    )

    features.to_parquet(
        output,
        index=False
    )

    print(
        f"    Features: {X.shape[1]}"
    )

    print("    Saved successfully.")

    return features


# ============================================================
# MEAJOR
# ============================================================

def process_meajor():

    print("\n[2/2] Feature engineering MeAJOR...")

    path = (
        PROCESSED_DIR
        / "meajor_emails.parquet"
    )

    df = pd.read_parquet(path)

    print(
        f"    Rows: {len(df):,}"
    )

    X = extract_email_features(df)

    y = pd.to_numeric(
        df["label"],
        errors="coerce"
    ).astype(int)

    features = X.copy()

    features["label"] = y.values

    output = (
        PROCESSED_DIR
        / "meajor_email_features.parquet"
    )

    features.to_parquet(
        output,
        index=False
    )

    print(
        f"    Features: {X.shape[1]}"
    )

    print("    Saved successfully.")

    return features


# ============================================================
# MAIN
# ============================================================

if __name__ == "__main__":

    print("=" * 60)
    print("EMAIL FEATURE ENGINEERING")
    print("=" * 60)

    process_champa()

    process_meajor()

    print("\n" + "=" * 60)
    print("EMAIL FEATURE ENGINEERING COMPLETED")
    print("=" * 60)