from datasets import load_dataset
from pathlib import Path

# Project root
BASE_DIR = Path(__file__).resolve().parents[3]

# Where the raw dataset will be stored
OUTPUT_DIR = BASE_DIR / "data" / "raw" / "fed_phishing_urls"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# Download dataset
dataset = load_dataset("flwrlabs/fed-phishing-urls")

# Save each split
dataset["train"].to_parquet(OUTPUT_DIR / "train.parquet")
dataset["test"].to_parquet(OUTPUT_DIR / "test.parquet")

print("Federated Phishing URLs saved successfully!")
print(f"Location: {OUTPUT_DIR}")