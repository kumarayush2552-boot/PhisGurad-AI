from pathlib import Path
import pandas as pd
from scipy.io import arff


# ============================================================
# PATHS
# ============================================================

BASE_DIR = Path(__file__).resolve().parents[3]

RAW_DIR = BASE_DIR / "data" / "raw"
PROCESSED_DIR = BASE_DIR / "data" / "processed"

PROCESSED_DIR.mkdir(parents=True, exist_ok=True)


# ============================================================
# COMMON CLEANING
# ============================================================

def clean_url(url):
    if pd.isna(url):
        return ""

    return str(url).strip()


# ============================================================
# FEDERATED PHISHING URLS
# ============================================================

def process_federated():

    print("\n[1/3] Processing Federated Phishing URLs...")

    train_path = RAW_DIR / "fed_phishing_urls" / "train.parquet"
    test_path = RAW_DIR / "fed_phishing_urls" / "test.parquet"

    train = pd.read_parquet(train_path)
    test = pd.read_parquet(test_path)

    train = train[["url", "label"]].copy()
    test = test[["url", "label"]].copy()

    train["url"] = train["url"].apply(clean_url)
    test["url"] = test["url"].apply(clean_url)

    train = train[train["url"] != ""]
    test = test[test["url"] != ""]

    train["label"] = train["label"].astype(int)
    test["label"] = test["label"].astype(int)

    train.to_parquet(
        PROCESSED_DIR / "fed_urls_train.parquet",
        index=False
    )

    test.to_parquet(
        PROCESSED_DIR / "fed_urls_test.parquet",
        index=False
    )

    print(f"    Train: {len(train):,}")
    print(f"    Test : {len(test):,}")
    print("    Saved successfully.")


# ============================================================
# PHIUSIIL
# ============================================================

def process_phiusiil():

    print("\n[2/3] Processing PhiUSIIL...")

    path = (
        RAW_DIR
        / "phiusiil"
        / "PhiUSIIL_Phishing_URL_Dataset.csv"
    )

    df = pd.read_csv(path, low_memory=False)

    # Keep URL and label for our common URL pipeline
    df = df[["URL", "label"]].copy()

    df.rename(
        columns={"URL": "url"},
        inplace=True
    )

    df["url"] = df["url"].apply(clean_url)

    df = df[df["url"] != ""]

    df["label"] = df["label"].astype(int)

    df.to_parquet(
        PROCESSED_DIR / "phiusiil_urls.parquet",
        index=False
    )

    print(f"    Rows: {len(df):,}")
    print("    Saved successfully.")


# ============================================================
# UCI PHISHING WEBSITES
# ============================================================

def process_uci():

    print("\n[3/3] Processing UCI Phishing Websites...")

    path = (
        RAW_DIR
        / "uci_phishing_websites"
        / "Training Dataset.arff"
    )

    data, meta = arff.loadarff(path)

    df = pd.DataFrame(data)

    # Convert byte values to strings
    for column in df.columns:
        if df[column].dtype == object:
            df[column] = df[column].apply(
                lambda x: x.decode("utf-8")
                if isinstance(x, bytes)
                else x
            )

    # UCI dataset does NOT contain the original URL.
    # Therefore we preserve its engineered features.
    df["Result"] = df["Result"].astype(int)

    df.to_parquet(
        PROCESSED_DIR / "uci_phishing_websites.parquet",
        index=False
    )

    print(f"    Rows: {len(df):,}")
    print(f"    Columns: {len(df.columns)}")
    print("    Saved successfully.")


# ============================================================
# MAIN
# ============================================================

if __name__ == "__main__":

    print("=" * 60)
    print("URL DATA PREPROCESSING")
    print("=" * 60)

    process_federated()
    process_phiusiil()
    process_uci()

    print("\n" + "=" * 60)
    print("ALL URL DATASETS PROCESSED SUCCESSFULLY")
    print("=" * 60)

    print("\nProcessed files:")

    for file in sorted(PROCESSED_DIR.glob("*")):
        print(f"  - {file.name}")