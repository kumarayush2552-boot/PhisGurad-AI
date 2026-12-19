from pathlib import Path
import pandas as pd

BASE_DIR = Path(__file__).resolve().parents[3]
DATA_DIR = BASE_DIR / "data" / "raw" / "uci_phishing_websites"

if not DATA_DIR.exists():
    raise FileNotFoundError(f"Dataset folder not found: {DATA_DIR}")

arff_files = list(DATA_DIR.glob("*.arff"))

if arff_files:
    from scipy.io import arff
    FILE_PATH = arff_files[0]
    print(f"Loading ARFF: {FILE_PATH.name}")
    data, meta = arff.loadarff(FILE_PATH)
    df = pd.DataFrame(data)

    for column in df.columns:
        if df[column].dtype == object:
            df[column] = df[column].apply(
                lambda x: x.decode("utf-8") if isinstance(x, bytes) else x
            )
else:
    csv_files = list(DATA_DIR.glob("*.csv"))
    if not csv_files:
        raise FileNotFoundError(
            f"No .arff or .csv file found in {DATA_DIR}"
        )
    FILE_PATH = csv_files[0]
    print(f"Loading CSV: {FILE_PATH.name}")
    df = pd.read_csv(FILE_PATH, low_memory=False)

print("\nUCI Phishing Websites dataset loaded successfully!")
print(f"Rows: {len(df):,}")
print(f"Columns: {len(df.columns)}")
print("\nColumns:")
print(df.columns.tolist())
print("\nFirst 5 rows:")
print(df.head())
