from pathlib import Path
import re
import pandas as pd
import numpy as np


# ============================================================
# PATHS
# ============================================================

ROOT = Path(__file__).resolve().parents[3]

RAW_DIR = ROOT / "data" / "raw"
CHAMPA_DIR = RAW_DIR / "champa"
MEAJOR_DIR = RAW_DIR / "meajor"

PROCESSED_DIR = ROOT / "data" / "processed"
PROCESSED_DIR.mkdir(parents=True, exist_ok=True)


# ============================================================
# COLUMN DETECTION
# ============================================================

def find_column(df, possible_names):
    """
    Find a column using several possible names.
    """

    normalized = {
        str(col).strip().lower().replace(" ", "_"): col
        for col in df.columns
    }

    for name in possible_names:
        key = name.lower().replace(" ", "_")

        if key in normalized:
            return normalized[key]

    return None


def prepare_text_columns(df):
    """
    Preserve the original email text.
    """

    subject_col = find_column(
        df,
        [
            "subject",
            "email_subject",
            "subject_line",
            "mail_subject",
        ],
    )

    body_col = find_column(
        df,
        [
            "body",
            "email_body",
            "message",
            "email_text",
            "text",
            "content",
            "mail_body",
        ],
    )

    sender_col = find_column(
        df,
        [
            "sender",
            "from",
            "from_address",
            "sender_address",
            "email",
            "email_address",
            "mail_from",
        ],
    )

    if subject_col:
        df["subject"] = df[subject_col].fillna("").astype(str)
    else:
        df["subject"] = ""

    if body_col:
        df["body"] = df[body_col].fillna("").astype(str)
    else:
        df["body"] = ""

    if sender_col:
        df["sender"] = df[sender_col].fillna("").astype(str)
    else:
        df["sender"] = ""

    print(f"Subject column: {subject_col}")
    print(f"Body column:    {body_col}")
    print(f"Sender column:  {sender_col}")

    return df


# ============================================================
# LABEL
# ============================================================

def prepare_label(df):

    label_col = find_column(
        df,
        [
            "label",
            "class",
            "target",
            "is_phishing",
            "phishing",
            "result",
        ],
    )

    if label_col is None:
        raise ValueError(
            "Could not find a label column."
        )

    print(f"Label column:   {label_col}")

    labels = df[label_col]

    # Numeric labels
    numeric = pd.to_numeric(
        labels,
        errors="coerce"
    )

    if numeric.notna().sum() > 0:

        df["label"] = numeric

    else:

        # Text labels
        text = (
            labels
            .astype(str)
            .str.strip()
            .str.lower()
        )

        phishing_values = {
            "1",
            "phishing",
            "spam",
            "malicious",
            "fraud",
            "fraudulent",
            "scam",
            "yes",
            "true",
        }

        legitimate_values = {
            "0",
            "legitimate",
            "ham",
            "benign",
            "safe",
            "normal",
            "no",
            "false",
        }

        df["label"] = text.map(
            lambda x:
            1 if x in phishing_values
            else 0 if x in legitimate_values
            else np.nan
        )

    df = df.dropna(subset=["label"])

    df["label"] = df["label"].astype(int)

    return df


# ============================================================
# EMAIL FEATURE ENGINEERING
# ============================================================

def count_words(text):
    return len(
        re.findall(
            r"\b\w+\b",
            text
        )
    )


def count_urls(text):
    return len(
        re.findall(
            r"https?://|www\.",
            text,
            flags=re.IGNORECASE
        )
    )


def has_pattern(text, pattern):

    return int(
        bool(
            re.search(
                pattern,
                text,
                flags=re.IGNORECASE
            )
        )
    )


def create_features(df):

    subject = df["subject"].fillna("").astype(str)
    body = df["body"].fillna("").astype(str)
    sender = df["sender"].fillna("").astype(str)

    # --------------------------------------------------------
    # Basic lengths
    # --------------------------------------------------------

    df["subject_length"] = subject.str.len()

    df["body_length"] = body.str.len()

    df["subject_word_count"] = subject.apply(
        count_words
    )

    df["body_word_count"] = body.apply(
        count_words
    )

    # --------------------------------------------------------
    # Body character features
    # --------------------------------------------------------

    df["body_digit_count"] = body.apply(
        lambda x: sum(c.isdigit() for c in x)
    )

    df["body_uppercase_count"] = body.apply(
        lambda x: sum(c.isupper() for c in x)
    )

    df["body_special_char_count"] = body.apply(
        lambda x: sum(
            not c.isalnum() and not c.isspace()
            for c in x
        )
    )

    df["body_exclamation_count"] = body.str.count(
        "!"
    )

    df["body_question_count"] = body.str.count(
        r"\?"
    )

    df["body_digit_ratio"] = (
        df["body_digit_count"]
        / df["body_length"].replace(0, 1)
    )

    df["body_uppercase_ratio"] = (
        df["body_uppercase_count"]
        / df["body_length"].replace(0, 1)
    )

    # --------------------------------------------------------
    # URL / HTML features
    # --------------------------------------------------------

    df["body_url_count"] = body.apply(
        count_urls
    )

    df["has_url"] = (
        df["body_url_count"] > 0
    ).astype(int)

    df["has_html"] = body.apply(
        lambda x: has_pattern(
            x,
            r"<html|<body|<div|<a\s"
        )
    )

    df["has_script"] = body.apply(
        lambda x: has_pattern(
            x,
            r"<script"
        )
    )

    df["has_form"] = body.apply(
        lambda x: has_pattern(
            x,
            r"<form"
        )
    )

    # --------------------------------------------------------
    # Suspicious terms
    # --------------------------------------------------------

    terms = {
        "term_urgent": r"\burgent\b",
        "term_verify": r"\bverify\b",
        "term_verification": r"\bverification\b",
        "term_account": r"\baccount\b",
        "term_password": r"\bpassword\b",
        "term_login": r"\blogin\b",
        "term_signin": r"\bsign[\s-]?in\b",
        "term_security": r"\bsecurity\b",
        "term_suspended": r"\bsuspended\b",
        "term_suspension": r"\bsuspension\b",
        "term_confirm": r"\bconfirm\b",
        "term_confirmation": r"\bconfirmation\b",
        "term_click_here": r"click\s+here",
        "term_update_your": r"update\s+your",
        "term_payment": r"\bpayment\b",
        "term_billing": r"\bbilling\b",
        "term_bank": r"\bbank\b",
        "term_wallet": r"\bwallet\b",
        "term_invoice": r"\binvoice\b",
        "term_limited_time": r"limited\s+time",
        "term_action_required": r"action\s+required",
        "term_reset": r"\breset\b",
    }

    combined_text = (
        subject + " " + body
    )

    for feature_name, pattern in terms.items():

        df[feature_name] = combined_text.apply(
            lambda x: has_pattern(
                x,
                pattern
            )
        )

    # --------------------------------------------------------
    # Sender features
    # --------------------------------------------------------

    df["sender_length"] = sender.str.len()

    df["sender_has_at"] = sender.str.contains(
        "@",
        regex=False
    ).astype(int)

    df["sender_digit_count"] = sender.apply(
        lambda x: sum(c.isdigit() for c in x)
    )

    # --------------------------------------------------------
    # Attachment features
    # --------------------------------------------------------

    attachment_col = find_column(
        df,
        [
            "attachments",
            "attachment",
            "attachment_count",
            "number_of_attachments",
        ],
    )

    if attachment_col:

        numeric_attachment = pd.to_numeric(
            df[attachment_col],
            errors="coerce"
        ).fillna(0)

        df["attachment_count"] = numeric_attachment

    else:

        df["attachment_count"] = 0

    df["has_attachments"] = (
        df["attachment_count"] > 0
    ).astype(int)

    return df


# ============================================================
# CLEAN DATA TYPES
# ============================================================

def clean_for_parquet(df):

    object_columns = df.select_dtypes(
        include=["object"]
    ).columns

    for col in object_columns:

        df[col] = (
            df[col]
            .fillna("")
            .astype(str)
        )

    numeric_columns = df.select_dtypes(
        include=[np.number]
    ).columns

    for col in numeric_columns:

        df[col] = df[col].replace(
            [np.inf, -np.inf],
            np.nan
        )

        df[col] = df[col].fillna(0)

    return df


# ============================================================
# CHAMPA
# ============================================================

def process_champa():

    print("\n" + "=" * 70)
    print("PROCESSING CHAMPA")
    print("=" * 70)

    csv_files = sorted(
        CHAMPA_DIR.glob("*.csv")
    )

    if not csv_files:
        raise FileNotFoundError(
            f"No CSV files found in {CHAMPA_DIR}"
        )

    frames = []

    for file in csv_files:

        print(f"\nReading: {file.name}")

        try:

            temp = pd.read_csv(
                file,
                engine="python",
                on_bad_lines="skip",
            )

        except Exception as e:

            print(
                f"Failed to read {file.name}: {e}"
            )

            continue

        print(
            f"Rows loaded: {len(temp):,}"
        )

        temp = prepare_text_columns(temp)

        temp = prepare_label(temp)

        temp["source_dataset"] = file.stem

        frames.append(temp)

    if not frames:
        raise RuntimeError(
            "No Champa files could be processed."
        )

    df = pd.concat(
        frames,
        ignore_index=True,
        sort=False
    )

    print(
        f"\nCombined Champa rows: "
        f"{len(df):,}"
    )

    df = create_features(df)

    df = clean_for_parquet(df)

    output = (
        PROCESSED_DIR
        / "champa_email_features.parquet"
    )

    df.to_parquet(
        output,
        index=False
    )

    print(
        f"\nSaved: {output}"
    )

    print(
        f"Final shape: {df.shape}"
    )

    print(
        "\nLabel distribution:"
    )

    print(
        df["label"].value_counts()
    )

    print(
        "\nText preview:"
    )

    print(
        df[
            [
                "subject",
                "body",
                "sender",
                "label",
            ]
        ].head(3).to_string()
    )


# ============================================================
# MEAJOR
# ============================================================

def process_meajor():

    print("\n" + "=" * 70)
    print("PROCESSING MEAJOR")
    print("=" * 70)

    files = list(
        MEAJOR_DIR.glob("*.parquet*")
    )

    if not files:
        raise FileNotFoundError(
            f"No MeAJOR parquet file found in {MEAJOR_DIR}"
        )

    file = files[0]

    print(
        f"Reading: {file.name}"
    )

    df = pd.read_parquet(file)

    print(
        f"Rows loaded: {len(df):,}"
    )

    print(
        "\nOriginal columns:"
    )

    print(
        df.columns.tolist()
    )

    df = prepare_text_columns(df)

    df = prepare_label(df)

    df["source_dataset"] = "meajor"

    df = create_features(df)

    df = clean_for_parquet(df)

    output = (
        PROCESSED_DIR
        / "meajor_email_features.parquet"
    )

    df.to_parquet(
        output,
        index=False
    )

    print(
        f"\nSaved: {output}"
    )

    print(
        f"Final shape: {df.shape}"
    )

    print(
        "\nLabel distribution:"
    )

    print(
        df["label"].value_counts()
    )

    print(
        "\nText preview:"
    )

    print(
        df[
            [
                "subject",
                "body",
                "sender",
                "label",
            ]
        ].head(3).to_string()
    )


# ============================================================
# MAIN
# ============================================================

if __name__ == "__main__":

    process_champa()

    process_meajor()

    print("\n" + "=" * 70)
    print("EMAIL PREPROCESSING COMPLETE")
    print("=" * 70)