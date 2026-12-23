"""Run and compare the 30-, 100-, and 200-epoch autoencoder experiments.

Usage:
    python run_all_epochs.py                 # Train all 3 budgets, evaluate, and plot
    python run_all_epochs.py --evaluate-only # Reuse saved checkpoints to rebuild tables & plots
"""

import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

from src.model import Autoencoder
from src.data_loader import load_and_preprocess
from src.inspect_dataset import main as inspect_dataset
from experiments.config import (
    LATENT_DIMENSIONS,
    RANDOM_SEED,
    BATCH_SIZE,
    LEARNING_RATE,
)
from experiments.train import train_autoencoder
from experiments.evaluate import evaluate_models
from experiments.create_final_results import create_final_comparison
from experiments.visualize_all_experiments import visualize_all_experiments


RESULTS_DIR = Path("outputs/results")
FIGURES_DIR = Path("outputs/figures")
CHECKPOINTS_DIR = Path("outputs/checkpoints")

EPOCH_CONFIGS = [
    (30, "baseline", ""),
    (100, "extended_100_epochs", "_extended_100_epochs"),
    (200, "extended_200_epochs", "_extended_200_epochs"),
]

SAMPLE_IDS = [5, 13, 141, 1572]


def train_all_budgets():
    for epochs, exp_name, _suffix in EPOCH_CONFIGS:
        print("\n" + "=" * 60)
        print(f"TRAINING BUDGET: {epochs} EPOCHS ({exp_name})")
        print("=" * 60)
        for latent_dim in LATENT_DIMENSIONS:
            train_autoencoder(
                latent_dim=latent_dim,
                epochs=epochs,
                batch_size=BATCH_SIZE,
                learning_rate=LEARNING_RATE,
                seed=RANDOM_SEED,
                experiment_name=exp_name,
            )


def build_all_epochs_comparison():
    base = pd.read_csv(RESULTS_DIR / "test_mse_comparison.csv")
    ext100 = pd.read_csv(RESULTS_DIR / "extended_test_mse_comparison.csv")
    ext200 = pd.read_csv(RESULTS_DIR / "final_200_epoch_results.csv")

    rows = []
    for label, df in [(30, base), (100, ext100), (200, ext200)]:
        for _, row in df.iterrows():
            rows.append({
                "epochs": label,
                "latent_dim": int(row["latent_dim"]),
                "best_epoch": int(row["best_epoch"]),
                "validation_mse": float(row["validation_mse"]),
                "test_mse": float(row["test_mse"]),
            })

    comparison = pd.DataFrame(rows).sort_values(
        ["latent_dim", "epochs"]
    ).reset_index(drop=True)

    output_path = RESULTS_DIR / "all_epochs_comparison.csv"
    comparison.to_csv(output_path, index=False)

    print("\nALL EPOCHS COMPARISON (30 vs 100 vs 200)")
    print(comparison.to_string(index=False))
    print(f"\nSaved: {output_path}")

    return comparison


def plot_all_epochs_test_mse(comparison):
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    epoch_values = [30, 100, 200]
    x = np.arange(len(LATENT_DIMENSIONS))
    width = 0.25

    fig, ax = plt.subplots(figsize=(9, 5))

    for idx, epochs in enumerate(epoch_values):
        subset = (
            comparison[comparison["epochs"] == epochs]
            .sort_values("latent_dim")
        )
        bars = ax.bar(
            x + (idx - 1) * width,
            subset["test_mse"],
            width=width,
            label=f"{epochs} epochs",
        )
        for bar, val in zip(bars, subset["test_mse"]):
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                val + 0.0008,
                f"{val:.4f}",
                ha="center",
                va="bottom",
                fontsize=8,
            )

    ax.set_xticks(x)
    ax.set_xticklabels([f"{k}D" for k in LATENT_DIMENSIONS])
    ax.set_xlabel("Latent Dimension")
    ax.set_ylabel("Held-out Test MSE")
    ax.set_title("Test Reconstruction MSE Across Training Budgets (30 / 100 / 200 Epochs)")
    ax.legend()
    ax.grid(axis="y", alpha=0.3)

    fig.tight_layout()
    output_path = FIGURES_DIR / "all_epochs_test_mse.png"
    fig.savefig(output_path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: {output_path}")


def plot_all_epochs_training_curves():
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    fig, axes = plt.subplots(1, 3, figsize=(16, 5), sharey=True)

    for ax, latent_dim in zip(axes, LATENT_DIMENSIONS):
        history_path = (
            RESULTS_DIR / f"history_{latent_dim}d_extended_200_epochs.csv"
        )
        history_df = pd.read_csv(history_path)

        ax.plot(
            history_df["epoch"],
            history_df["train_loss"],
            label="Training loss",
        )
        ax.plot(
            history_df["epoch"],
            history_df["validation_loss"],
            label="Validation loss",
        )
        ax.axvline(30, color="gray", linestyle="--", linewidth=1, label="30 epochs")
        ax.axvline(100, color="black", linestyle=":", linewidth=1, label="100 epochs")

        ax.set_title(f"{latent_dim}D Autoencoder (0–200 Epochs)")
        ax.set_xlabel("Epoch")
        ax.grid(True, alpha=0.3)

    axes[0].set_ylabel("MSE")
    axes[0].legend(fontsize=8)

    fig.suptitle("Training & Validation Loss Curves Over 200 Epochs", fontsize=14)
    fig.tight_layout()

    output_path = FIGURES_DIR / "all_epochs_training_curves.png"
    fig.savefig(output_path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: {output_path}")


def plot_all_epochs_reconstructions():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    _, _, X_test, test_ids = load_and_preprocess()

    positions = [
        int(np.where(test_ids == sid)[0][0])
        for sid in SAMPLE_IDS
    ]

    ncols = 1 + len(LATENT_DIMENSIONS) * len(EPOCH_CONFIGS)
    fig, axes = plt.subplots(
        len(SAMPLE_IDS),
        ncols,
        figsize=(21, 10.5),
    )

    # Preload models once
    models = {}
    for latent_dim in LATENT_DIMENSIONS:
        for epochs, _name, suffix in EPOCH_CONFIGS:
            ckpt_path = CHECKPOINTS_DIR / f"autoencoder_{latent_dim}d{suffix}.pth"
            ckpt = torch.load(ckpt_path, map_location=device, weights_only=True)
            model = Autoencoder(latent_dim).to(device)
            model.load_state_dict(ckpt["model_state_dict"])
            model.eval()
            models[(latent_dim, epochs)] = model

    for row, (sid, pos) in enumerate(zip(SAMPLE_IDS, positions)):
        original = X_test[pos].unsqueeze(0).to(device)
        axes[row, 0].imshow(
            original.cpu().numpy().reshape(8, 8),
            cmap="gray",
            vmin=0,
            vmax=1,
        )
        if row == 0:
            axes[row, 0].set_title("Original", fontsize=10)
        axes[row, 0].set_ylabel(f"ID {sid}", fontsize=10)

        col = 1
        for latent_dim in LATENT_DIMENSIONS:
            for epochs, _name, _suffix in EPOCH_CONFIGS:
                with torch.no_grad():
                    recon = models[(latent_dim, epochs)](original)
                    mse = ((recon - original) ** 2).mean().item()

                axes[row, col].imshow(
                    recon.cpu().numpy().reshape(8, 8),
                    cmap="gray",
                    vmin=0,
                    vmax=1,
                )
                axes[row, col].set_title(
                    f"{latent_dim}D · {epochs}ep\n{mse:.4f}",
                    fontsize=8,
                )
                col += 1

    for ax in axes.flat:
        ax.set_xticks([])
        ax.set_yticks([])

    fig.suptitle(
        "Reconstructions Across Bottleneck Sizes & Training Budgets (30 / 100 / 200 Epochs)",
        fontsize=14,
    )
    fig.tight_layout(h_pad=2.0, rect=[0, 0, 1, 0.96])

    output_path = FIGURES_DIR / "all_epochs_reconstruction_comparison.png"
    fig.savefig(output_path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: {output_path}")


def main(evaluate_only=False):
    inspect_dataset()

    if not evaluate_only:
        train_all_budgets()

    # Evaluate all 9 checkpoints (30, 100, and 200 epochs)
    evaluate_models()

    # Build consolidated comparison CSV & line chart
    create_final_comparison()

    # Generate unified 4x10 reconstruction grid across all 9 models
    visualize_all_experiments()

    # Build combined multi-epoch tidy table and extra comparison plots
    comparison = build_all_epochs_comparison()
    plot_all_epochs_test_mse(comparison)
    plot_all_epochs_training_curves()
    plot_all_epochs_reconstructions()

    print("\nAll 30-, 100-, and 200-epoch experiments and comparisons completed.")


if __name__ == "__main__":
    main(evaluate_only="--evaluate-only" in sys.argv)
