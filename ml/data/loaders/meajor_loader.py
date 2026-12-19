from pathlib import Path
import pandas as pd

BASE_DIR = Path(__file__).resolve().parents[3]
FILE_PATH = BASE_DIR / "data" / "raw" / "meajor" / "meajor_cleaned_preprocessed.parquet.gzip"

if not FILE_PATH.exists():
    raise FileNotFoundError(f"MeAJOR dataset not found: {FILE_PATH}")

df = pd.read_parquet(FILE_PATH)

print("MeAJOR dataset loaded successfully!")
print(f"Rows: {len(df):,}")
print(f"Columns: {len(df.columns)}")
print("\nColumns:")
print(df.columns.tolist())
print("\nFirst 5 rows:")
print(df.head())
