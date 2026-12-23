
from pathlib import Path

import pandas as pd 
import numpy as np 


# ==========================================
# 1. Dataset configuration
# ==========================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATASET_PATH = PROJECT_ROOT / "data" / "digits_autoencoder.csv"

EXPECTED_SPLITS = {
    "train": 1257,
    "validation": 270,
    "test": 270,
}

PIXEL_COLUMNS = [
    f"pixel_{i:02d}" for i in range(64)
]

METADATA_COLUMNS = ["sample_id", "split"]


# ==========================================
# 2. Load dataset
# ==========================================

def load_dataset(path):
    if not path.exists():
        raise FileNotFoundError(
            f"Dataset not found: {path}"
        )

    df = pd.read_csv(path)

    print("\n========== DATASET LOADED ==========")
    print(f"Dataset shape: {df.shape}")
    print(f"Number of images: {len(df)}")

    return df


# ==========================================
# 3. Verify dataset structure
# ==========================================

def verify_structure(df):

    expected_columns = (
        METADATA_COLUMNS + PIXEL_COLUMNS
    )

    missing_columns = [
        col for col in expected_columns
        if col not in df.columns
    ]

    unexpected_columns = [
        col for col in df.columns
        if col not in expected_columns
    ]

    print("\n========== STRUCTURE CHECK ==========")

    print(f"Expected columns: {len(expected_columns)}")
    print(f"Actual columns: {len(df.columns)}")

    assert not missing_columns, (
        f"Missing columns: {missing_columns}"
    )

    assert not unexpected_columns, (
        f"Unexpected columns: {unexpected_columns}"
    )

    assert list(df.columns) == expected_columns, (
        "Column names or ordering do not match "
        "the expected dataset format."
    )

    print("Column structure: PASSED")


# ==========================================
# 4. Verify dataset partitions
# ==========================================

def verify_splits(df):

    actual_counts = df["split"].value_counts().to_dict()

    print("\n========== SPLIT DISTRIBUTION ==========")

    print(df["split"].value_counts())

    assert actual_counts == EXPECTED_SPLITS, (
        f"Incorrect split distribution: {actual_counts}"
    )

    print("Partition counts: PASSED")


# ==========================================
# 5. Check missing values
# ==========================================

def verify_missing_values(df):

    print("\n========== MISSING VALUES ==========")

    missing = df.isnull().sum()

    print(missing[missing > 0])

    assert df.isnull().sum().sum() == 0, (
        "Dataset contains missing values."
    )

    print("Missing value check: PASSED")


# ==========================================
# 6. Check sample IDs
# ==========================================

def verify_sample_ids(df):

    print("\n========== SAMPLE ID CHECK ==========")

    assert df["sample_id"].notna().all(), (
        "Sample IDs contain missing values."
    )

    duplicate_count = df["sample_id"].duplicated().sum()

    print(f"Duplicate sample IDs: {duplicate_count}")

    assert duplicate_count == 0, (
        "Sample IDs must be unique."
    )

    print("Sample ID check: PASSED")


# ==========================================
# 7. Verify pixel values
# ==========================================

def verify_pixels(df):

    pixels = df[PIXEL_COLUMNS]

    print("\n========== PIXEL CHECK ==========")

    print(f"Minimum pixel value: {pixels.min().min()}")
    print(f"Maximum pixel value: {pixels.max().max()}")

    print(
        f"Pixel data type:\n{pixels.dtypes.value_counts()}"
    )

    assert np.isfinite(pixels.to_numpy()).all(), (
        "Pixel values contain infinity or NaN."
    )

    assert pixels.min().min() >= 0, (
        "Pixel values below zero found."
    )

    assert pixels.max().max() <= 16, (
        "Pixel values above 16 found."
    )

    assert np.equal(
        pixels.to_numpy(),
        np.floor(pixels.to_numpy())
    ).all(), "Pixel values must be integers."

    print("Pixel range and integer checks: PASSED")


# ==========================================
# 8. Display statistics
# ==========================================

def display_statistics(df):

    print("\n========== PIXEL STATISTICS ==========")

    print(df[PIXEL_COLUMNS].describe())

    print("\n========== SAMPLE RECORDS ==========")

    print(df.head(5))


# ==========================================
# 9. Run all checks
# ==========================================

def main():

    df = load_dataset(DATASET_PATH)

    verify_structure(df)
    verify_splits(df)
    verify_missing_values(df)
    verify_sample_ids(df)
    verify_pixels(df)

    display_statistics(df)

    print("\n===================================")
    print("ALL DATASET INSPECTION CHECKS PASSED")
    print("===================================")


if __name__ == "__main__":
    main()
