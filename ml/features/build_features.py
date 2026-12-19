from pathlib import Path
import sys


# ============================================================
# PATH
# ============================================================

BASE_DIR = Path(__file__).resolve().parents[2]

ML_DIR = BASE_DIR / "ml"

if str(ML_DIR) not in sys.path:
    sys.path.insert(0, str(ML_DIR))


# ============================================================
# IMPORT FEATURE MODULES
# ============================================================

from features.url_features import (
    process_federated,
    process_phiusiil,
    process_uci
)

from features.email_features import (
    process_champa,
    process_meajor
)


# ============================================================
# MAIN
# ============================================================

if __name__ == "__main__":

    print("=" * 60)
    print("PHISHING DETECTION - FEATURE ENGINEERING")
    print("=" * 60)

    # --------------------------------------------------------
    # URL FEATURES
    # --------------------------------------------------------

    process_federated()

    process_phiusiil()

    process_uci()

    # --------------------------------------------------------
    # EMAIL FEATURES
    # --------------------------------------------------------

    process_champa()

    process_meajor()

    # --------------------------------------------------------
    # COMPLETE
    # --------------------------------------------------------

    print("\n" + "=" * 60)
    print("ALL FEATURE ENGINEERING COMPLETED")
    print("=" * 60)

    print("\nGenerated feature files:")

    processed_dir = (
        BASE_DIR
        / "data"
        / "processed"
    )

    feature_files = [
        "fed_url_features_train.parquet",
        "fed_url_features_test.parquet",
        "phiusiil_url_features.parquet",
        "uci_url_features.parquet",
        "champa_email_features.parquet",
        "meajor_email_features.parquet"
    ]

    for filename in feature_files:

        path = processed_dir / filename

        if path.exists():

            print(f"  [OK] {filename}")

        else:

            print(f"  [MISSING] {filename}")

    print("\nDone.")