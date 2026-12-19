from pathlib import Path
import re
import numpy as np
import pandas as pd


# ============================================================
# PATHS
# ============================================================

BASE_DIR = Path(__file__).resolve().parents[2]

PROCESSED_DIR = BASE_DIR / "data" / "processed"
FEATURE_DIR = BASE_DIR / "ml" / "features"

FEATURE_DIR.mkdir(parents=True, exist_ok=True)


# ============================================================
# URL LEXICAL FEATURE EXTRACTION
# ============================================================

def extract_url_features(df):
    """
    Extract lexical URL features from a dataframe containing
    'url' and 'label'.

    These features are designed to work consistently across
    different URL datasets.
    """

    if "url" not in df.columns:
        raise ValueError(
            "Input dataframe must contain a 'url' column."
        )

    result = pd.DataFrame(index=df.index)

    urls = (
        df["url"]
        .fillna("")
        .astype(str)
        .str.strip()
    )

    # --------------------------------------------------------
    # Basic length features
    # --------------------------------------------------------

    result["url_length"] = urls.str.len()

    result["hostname_length"] = urls.apply(
        lambda x: len(
            re.sub(
                r"^https?://",
                "",
                x,
                flags=re.IGNORECASE
            ).split("/")[0]
        )
    )

    result["path_length"] = urls.apply(
        lambda x: len(
            x.split("/", 3)[-1]
        ) if "/" in x.replace("://", "") else 0
    )

    # --------------------------------------------------------
    # Character counts
    # --------------------------------------------------------

    result["dot_count"] = urls.str.count(r"\.")

    result["hyphen_count"] = urls.str.count("-")

    result["underscore_count"] = urls.str.count("_")

    result["slash_count"] = urls.str.count("/")

    result["question_count"] = urls.str.count(r"\?")

    result["equal_count"] = urls.str.count("=")

    result["ampersand_count"] = urls.str.count("&")

    result["at_count"] = urls.str.count("@")

    result["percent_count"] = urls.str.count("%")

    result["hash_count"] = urls.str.count("#")

    result["colon_count"] = urls.str.count(":")

    # --------------------------------------------------------
    # Special characters
    # --------------------------------------------------------

    result["special_char_count"] = urls.apply(
        lambda x: len(
            re.findall(
                r"[^a-zA-Z0-9]",
                x
            )
        )
    )

    # --------------------------------------------------------
    # Character composition
    # --------------------------------------------------------

    result["digit_count"] = urls.apply(
        lambda x: sum(c.isdigit() for c in x)
    )

    result["letter_count"] = urls.apply(
        lambda x: sum(c.isalpha() for c in x)
    )

    result["uppercase_count"] = urls.apply(
        lambda x: sum(c.isupper() for c in x)
    )

    result["lowercase_count"] = urls.apply(
        lambda x: sum(c.islower() for c in x)
    )

    # --------------------------------------------------------
    # Ratios
    # --------------------------------------------------------

    result["digit_ratio"] = (
        result["digit_count"]
        / result["url_length"].replace(0, 1)
    )

    result["letter_ratio"] = (
        result["letter_count"]
        / result["url_length"].replace(0, 1)
    )

    result["special_char_ratio"] = (
        result["special_char_count"]
        / result["url_length"].replace(0, 1)
    )

    # --------------------------------------------------------
    # Protocol
    # --------------------------------------------------------

    result["has_https"] = urls.str.lower().str.startswith(
        "https://"
    ).astype(int)

    result["has_http"] = urls.str.lower().str.startswith(
        "http://"
    ).astype(int)

    # --------------------------------------------------------
    # IP address detection
    # --------------------------------------------------------

    ip_pattern = (
        r"^(?:https?://)?"
        r"(?:\d{1,3}\.){3}\d{1,3}"
    )

    result["has_ip_address"] = urls.str.match(
        ip_pattern,
        case=False,
        na=False
    ).astype(int)

    # --------------------------------------------------------
    # URL shortening indicators
    # --------------------------------------------------------

    shortening_domains = [
        "bit.ly",
        "tinyurl.com",
        "t.co",
        "goo.gl",
        "ow.ly",
        "is.gd",
        "buff.ly",
        "rebrand.ly",
        "cutt.ly",
        "shorturl.at"
    ]

    result["is_shortened_url"] = urls.str.lower().apply(
        lambda x: int(
            any(domain in x for domain in shortening_domains)
        )
    )

    # --------------------------------------------------------
    # Suspicious URL patterns
    # --------------------------------------------------------

    result["has_at_symbol"] = (
        urls.str.contains("@", regex=False)
        .astype(int)
    )

    result["has_double_slash"] = (
        urls.str.contains("//", regex=False)
        .astype(int)
    )

    result["has_encoded_char"] = (
        urls.str.contains("%", regex=False)
        .astype(int)
    )

    result["has_hex_encoding"] = urls.str.contains(
        r"%[0-9a-fA-F]{2}",
        regex=True,
        na=False
    ).astype(int)

    result["has_suspicious_words"] = urls.str.lower().apply(
        lambda x: int(
            any(
                word in x
                for word in [
                    "login",
                    "signin",
                    "verify",
                    "verification",
                    "account",
                    "secure",
                    "security",
                    "update",
                    "confirm",
                    "password",
                    "bank",
                    "payment",
                    "billing",
                    "wallet",
                    "crypto",
                    "recover",
                    "unlock"
                ]
            )
        )
    )

    # --------------------------------------------------------
    # Subdomain estimation
    # --------------------------------------------------------

    def count_subdomains(url):

        try:

            hostname = re.sub(
                r"^https?://",
                "",
                url,
                flags=re.IGNORECASE
            ).split("/")[0]

            hostname = hostname.split(":")[0]

            parts = [
                p for p in hostname.split(".")
                if p
            ]

            if len(parts) > 2:
                return len(parts) - 2

            return 0

        except Exception:
            return 0

    result["subdomain_count"] = urls.apply(
        count_subdomains
    )

    # --------------------------------------------------------
    # Entropy
    # --------------------------------------------------------

    def calculate_entropy(value):

        if not value:
            return 0.0

        counts = {}

        for char in value:
            counts[char] = counts.get(char, 0) + 1

        probabilities = np.array(
            list(counts.values()),
            dtype=float
        ) / len(value)

        return float(
            -np.sum(
                probabilities
                * np.log2(probabilities)
            )
        )

    result["url_entropy"] = urls.apply(
        calculate_entropy
    )

    # --------------------------------------------------------
    # Long numeric sequences
    # --------------------------------------------------------

    result["long_digit_sequence"] = urls.apply(
        lambda x: int(
            bool(
                re.search(
                    r"\d{5,}",
                    x
                )
            )
        )
    )

    # --------------------------------------------------------
    # Long random-looking token
    # --------------------------------------------------------

    result["long_alphanumeric_token"] = urls.apply(
        lambda x: int(
            bool(
                re.search(
                    r"[A-Za-z0-9]{15,}",
                    x
                )
            )
        )
    )

    # --------------------------------------------------------
    # Domain-like structure
    # --------------------------------------------------------

    result["dot_ratio"] = (
        result["dot_count"]
        / result["url_length"].replace(0, 1)
    )

    result["hyphen_ratio"] = (
        result["hyphen_count"]
        / result["url_length"].replace(0, 1)
    )

    # --------------------------------------------------------
    # Clean numerical values
    # --------------------------------------------------------

    result = result.replace(
        [np.inf, -np.inf],
        0
    )

    result = result.fillna(0)

    # Convert everything to numeric
    result = result.astype(float)

    return result


# ============================================================
# PROCESS FEDERATED DATASET
# ============================================================

def process_federated():

    print("\n[1/3] Feature engineering Federated URLs...")

    train_path = (
        PROCESSED_DIR
        / "fed_urls_train.parquet"
    )

    test_path = (
        PROCESSED_DIR
        / "fed_urls_test.parquet"
    )

    train = pd.read_parquet(train_path)
    test = pd.read_parquet(test_path)

    print(
        f"    Train rows: {len(train):,}"
    )

    print(
        f"    Test rows : {len(test):,}"
    )

    X_train = extract_url_features(train)
    X_test = extract_url_features(test)

    y_train = train["label"].astype(int)
    y_test = test["label"].astype(int)

    train_features = X_train.copy()
    train_features["label"] = y_train.values

    test_features = X_test.copy()
    test_features["label"] = y_test.values

    train_output = (
        PROCESSED_DIR
        / "fed_url_features_train.parquet"
    )

    test_output = (
        PROCESSED_DIR
        / "fed_url_features_test.parquet"
    )

    train_features.to_parquet(
        train_output,
        index=False
    )

    test_features.to_parquet(
        test_output,
        index=False
    )

    print(
        f"    Features: {X_train.shape[1]}"
    )

    print("    Saved successfully.")

    return train_features, test_features


# ============================================================
# PROCESS PHIUSIIL
# ============================================================

def process_phiusiil():

    print("\n[2/3] Feature engineering PhiUSIIL...")

    path = (
        PROCESSED_DIR
        / "phiusiil_urls.parquet"
    )

    df = pd.read_parquet(path)

    print(
        f"    Rows: {len(df):,}"
    )

    X = extract_url_features(df)

    y = df["label"].astype(int)

    features = X.copy()
    features["label"] = y.values

    output = (
        PROCESSED_DIR
        / "phiusiil_url_features.parquet"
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
# PROCESS UCI
# ============================================================

def process_uci():

    print("\n[3/3] Processing UCI engineered features...")

    path = (
        PROCESSED_DIR
        / "uci_phishing_websites.parquet"
    )

    df = pd.read_parquet(path)

    print(
        f"    Rows: {len(df):,}"
    )

    if "Result" not in df.columns:
        raise ValueError(
            "UCI dataset does not contain 'Result'."
        )

    # Remove label
    X = df.drop(
        columns=["Result"]
    ).copy()

    # Convert everything to numeric
    for column in X.columns:

        X[column] = pd.to_numeric(
            X[column],
            errors="coerce"
        )

    X = X.replace(
        [np.inf, -np.inf],
        0
    )

    X = X.fillna(0)

    y = pd.to_numeric(
        df["Result"],
        errors="coerce"
    ).astype(int)

    features = X.copy()
    features["label"] = y.values

    output = (
        PROCESSED_DIR
        / "uci_url_features.parquet"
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
    print("URL FEATURE ENGINEERING")
    print("=" * 60)

    process_federated()

    process_phiusiil()

    process_uci()

    print("\n" + "=" * 60)
    print("URL FEATURE ENGINEERING COMPLETED")
    print("=" * 60)