from pathlib import Path
import pandas as pd


BASE_DIR = Path(__file__).resolve().parents[3]
DATA_DIR = BASE_DIR / "data" / "raw" / "champa"


if not DATA_DIR.exists():
    raise FileNotFoundError(
        f"Dataset folder not found: {DATA_DIR}"
    )


csv_files = sorted(DATA_DIR.glob("*.csv"))

if not csv_files:
    raise FileNotFoundError(
        f"No CSV files found in {DATA_DIR}"
    )


datasets = {}


for file in csv_files:

    print(f"\nLoading: {file.name}")

    try:
        # Normal CSV loading
        df = pd.read_csv(
            file,
            low_memory=False
        )

    except pd.errors.ParserError:

        print("Standard parser failed. Trying Python parser...")

        df = pd.read_csv(
            file,
            engine="python",
            on_bad_lines="warn"
        )

    datasets[file.stem] = df

    print(f"  Rows: {len(df):,}")
    print(f"  Columns: {len(df.columns)}")


print("\n" + "=" * 50)
print("Champa phishing email datasets loaded successfully!")
print("=" * 50)

print(f"Files loaded: {len(datasets)}")

for name, df in datasets.items():
    print(f"{name}: {len(df):,} rows × {len(df.columns)} columns")