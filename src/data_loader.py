
from pathlib import Path

import pandas as pd
import numpy as np
import torch
from torch.utils.data import TensorDataset, DataLoader


# ==========================================
# 1. Configuration
# ==========================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent

DATASET_PATH = (
    PROJECT_ROOT / "data" / "digits_autoencoder.csv"
)

PIXEL_COLUMNS = [
    f"pixel_{i:02d}" for i in range(64)
]

BATCH_SIZE = 64


# ==========================================
# 2. Load and preprocess data
# ==========================================

def load_and_preprocess():

    df = pd.read_csv(DATASET_PATH)

    # Separate metadata from image pixels
    metadata = df[["sample_id", "split"]].copy()

    # Extract only pixel columns
    pixel_data = df[PIXEL_COLUMNS].copy()

    # Convert to NumPy floating-point array
    X = pixel_data.to_numpy(dtype=np.float32)

    # Normalize pixel values from 0-16 to 0-1
    X = X / 16.0

    # Verify normalization
    assert X.min() >= 0.0
    assert X.max() <= 1.0
    assert np.isfinite(X).all()

    # Separate the predefined partitions
    train_mask = metadata["split"] == "train"
    val_mask = metadata["split"] == "validation"
    test_mask = metadata["split"] == "test"

    X_train = X[train_mask.to_numpy()]
    X_val = X[val_mask.to_numpy()]
    X_test = X[test_mask.to_numpy()]

    # Preserve test sample IDs for later comparison
    test_ids = metadata.loc[test_mask, "sample_id"].to_numpy()

    # Convert NumPy arrays into PyTorch tensors
    X_train = torch.tensor(X_train, dtype=torch.float32)
    X_val = torch.tensor(X_val, dtype=torch.float32)
    X_test = torch.tensor(X_test, dtype=torch.float32)

    print("\n========== PREPROCESSING RESULTS ==========")

    print("Training shape:", X_train.shape)
    print("Validation shape:", X_val.shape)
    print("Test shape:", X_test.shape)

    print("Data type:", X_train.dtype)

    print("Minimum normalized pixel:", X_train.min().item())
    print("Maximum normalized pixel:", X_train.max().item())

    return (
        X_train,
        X_val,
        X_test,
        test_ids
    )


# ==========================================
# 3. Create DataLoaders
# ==========================================

def create_dataloaders(
    X_train,
    X_val,
    X_test,
    batch_size=BATCH_SIZE,
    train_generator=None,
):

    # Shuffle training samples during training.
    # Validation and test order must remain fixed.

    train_dataset = TensorDataset(X_train)
    val_dataset = TensorDataset(X_val)
    test_dataset = TensorDataset(X_test)

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        generator=train_generator,
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False
    )

    return train_loader, val_loader, test_loader


# ==========================================
# 4. Main execution
# ==========================================

if __name__ == "__main__":

    X_train, X_val, X_test, test_ids = (
        load_and_preprocess()
    )

    train_loader, val_loader, test_loader = (
        create_dataloaders(
            X_train,
            X_val,
            X_test
        )
    )

    print("\n========== DATALOADER RESULTS ==========")

    print("Training batches:", len(train_loader))
    print("Validation batches:", len(val_loader))
    print("Test batches:", len(test_loader))

    first_batch = next(iter(train_loader))

    print("First training batch shape:", first_batch[0].shape)

    print("\nPREPROCESSING COMPLETED SUCCESSFULLY")
