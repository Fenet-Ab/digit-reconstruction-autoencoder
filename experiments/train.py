
import torch
import torch.nn as nn
import pandas as pd

from pathlib import Path

from src.model import Autoencoder
from src.data_loader import load_and_preprocess, create_dataloaders

from experiments.config import (
    RANDOM_SEED,
    EPOCHS,
    BATCH_SIZE,
    LEARNING_RATE,
    LATENT_DIMENSIONS,
    set_seed,
)


# ==========================================
# 1. TRAIN FOR ONE EPOCH
# ==========================================

def train_one_epoch(model, train_loader, criterion, optimizer, device):

    model.train()

    total_loss = 0.0
    total_samples = 0

    for (images,) in train_loader:

        images = images.to(device)

        # Clear previous gradients
        optimizer.zero_grad()

        # Forward pass
        reconstructed = model(images)

        # Calculate reconstruction loss
        loss = criterion(reconstructed, images)

        # Backpropagation
        loss.backward()

        # Update model weights
        optimizer.step()

        # Accumulate sample-weighted loss
        batch_size = images.size(0)

        total_loss += loss.item() * batch_size
        total_samples += batch_size

    return total_loss / total_samples


# ==========================================
# 2. VALIDATE FOR ONE EPOCH
# ==========================================

def validate_one_epoch(model, val_loader, criterion, device):

    model.eval()

    total_loss = 0.0
    total_samples = 0

    with torch.no_grad():

        for (images,) in val_loader:

            images = images.to(device)

            reconstructed = model(images)

            loss = criterion(reconstructed, images)

            batch_size = images.size(0)

            total_loss += loss.item() * batch_size
            total_samples += batch_size

    return total_loss / total_samples


# ==========================================
# 3. TRAIN ONE AUTOENCODER
# ==========================================

def train_autoencoder(
    latent_dim,
    epochs=EPOCHS,
    batch_size=BATCH_SIZE,
    learning_rate=LEARNING_RATE,
    seed=RANDOM_SEED,
    experiment_name="baseline"
):

    set_seed(seed)

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    print("\n" + "=" * 55)
    print(f"Experiment: {experiment_name}")
    print(f"Latent dimension: {latent_dim}")
    print(f"Epochs: {epochs}")
    print(f"Batch size: {batch_size}")
    print(f"Learning rate: {learning_rate}")
    print(f"Device: {device}")
    print("=" * 55)

    X_train, X_val, X_test, _ = load_and_preprocess()

    train_generator = torch.Generator()
    train_generator.manual_seed(seed)

    train_loader, val_loader, _ = create_dataloaders(
        X_train,
        X_val,
        X_test,
        batch_size=batch_size,
        train_generator=train_generator
    )

    model = Autoencoder(latent_dim=latent_dim).to(device)

    criterion = nn.MSELoss()

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=learning_rate
    )

    checkpoint_dir = Path("outputs/checkpoints")
    results_dir = Path("outputs/results")

    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    results_dir.mkdir(parents=True, exist_ok=True)

    suffix = "" if experiment_name == "baseline" else f"_{experiment_name}"

    checkpoint_path = (
        checkpoint_dir /
        f"autoencoder_{latent_dim}d{suffix}.pth"
    )

    best_val_loss = float("inf")
    best_epoch = None

    history = {
        "train_loss": [],
        "val_loss": []
    }

    for epoch in range(1, epochs + 1):

        train_loss = train_one_epoch(
            model, train_loader, criterion, optimizer, device
        )

        val_loss = validate_one_epoch(
            model, val_loader, criterion, device
        )

        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)

        if val_loss < best_val_loss:

            best_val_loss = val_loss
            best_epoch = epoch

            torch.save(
                {
                    "latent_dim": latent_dim,
                    "epoch": epoch,
                    "model_state_dict": model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "validation_loss": val_loss,
                    "random_seed": seed,
                    "epochs": epochs,
                    "batch_size": batch_size,
                    "learning_rate": learning_rate,
                    "experiment_name": experiment_name
                },
                checkpoint_path
            )

        print(
            f"Epoch [{epoch:03d}/{epochs}] "
            f"Train Loss: {train_loss:.6f} "
            f"Validation Loss: {val_loss:.6f}"
        )

    history_df = pd.DataFrame({
        "epoch": range(1, epochs + 1),
        "train_loss": history["train_loss"],
        "validation_loss": history["val_loss"]
    })

    history_path = (
        results_dir /
        f"history_{latent_dim}d{suffix}.csv"
    )

    history_df.to_csv(history_path, index=False)

    print("\nExperiment completed!")
    print(f"Best epoch: {best_epoch}")
    print(f"Best validation loss: {best_val_loss:.6f}")
    print(f"Checkpoint: {checkpoint_path}")
    print(f"History: {history_path}")

    return history, best_epoch, best_val_loss



# ==========================================
# 4. RUN ALL THREE EXPERIMENTS
# ==========================================

if __name__ == "__main__":

    experiment_results = {}

    for latent_dim in LATENT_DIMENSIONS:

        history, best_epoch, best_val_loss = train_autoencoder(
            latent_dim
        )

        experiment_results[latent_dim] = {
            "best_epoch": best_epoch,
            "best_validation_loss": best_val_loss
        }

    print("\n" + "=" * 50)
    print("ALL EXPERIMENTS COMPLETED")
    print("=" * 50)

    for latent_dim, result in experiment_results.items():

        print(
            f"{latent_dim}D | "
            f"Best epoch: {result['best_epoch']} | "
            f"Best validation loss: "
            f"{result['best_validation_loss']:.6f}"
        )
