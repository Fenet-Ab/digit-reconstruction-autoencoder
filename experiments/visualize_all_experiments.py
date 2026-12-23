
import torch
import matplotlib.pyplot as plt
import numpy as np

from pathlib import Path

from src.model import Autoencoder
from src.data_loader import load_and_preprocess


def visualize_all_experiments():

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    _, _, X_test, test_ids = load_and_preprocess()

    # Required assignment samples:
    # 5 and 13: two smallest test IDs
    # 141 and 1572: highest-error examples from original 2D model
    sample_ids = [5, 13, 141, 1572]

    latent_dimensions = [2, 8, 16]

    experiments = [
        ("30 epochs", "baseline"),
        ("100 epochs", "extended_100_epochs"),
        ("200 epochs", "extended_200_epochs")
    ]

    checkpoint_dir = Path("outputs/checkpoints")
    figure_dir = Path("outputs/figures")

    figure_dir.mkdir(parents=True, exist_ok=True)

    # Find sample positions in the same test set
    positions = []

    for sample_id in sample_ids:

        matches = np.where(test_ids == sample_id)[0]

        if len(matches) == 0:
            raise ValueError(
                f"Sample ID {sample_id} not found in test data."
            )

        positions.append(matches[0])

    # Load all nine models once
    models = {}

    for experiment_name, checkpoint_type in experiments:

        for latent_dim in latent_dimensions:

            if checkpoint_type == "baseline":
                filename = f"autoencoder_{latent_dim}d.pth"
            else:
                filename = (
                    f"autoencoder_{latent_dim}d_"
                    f"{checkpoint_type}.pth"
                )

            checkpoint_path = checkpoint_dir / filename

            if not checkpoint_path.exists():
                raise FileNotFoundError(
                    f"Checkpoint not found: {checkpoint_path}"
                )

            checkpoint = torch.load(
                checkpoint_path,
                map_location=device,
                weights_only=True
            )

            model = Autoencoder(latent_dim).to(device)

            model.load_state_dict(
                checkpoint["model_state_dict"]
            )

            model.eval()

            models[(checkpoint_type, latent_dim)] = model

            print(f"Loaded: {filename}")

    # Create one figure
    fig, axes = plt.subplots(
        nrows=len(sample_ids),
        ncols=10,
        figsize=(24, 11)
    )

    column_titles = [
        "Original",
        "2D\n30 epochs",
        "8D\n30 epochs",
        "16D\n30 epochs",
        "2D\n100 epochs",
        "8D\n100 epochs",
        "16D\n100 epochs",
        "2D\n200 epochs",
        "8D\n200 epochs",
        "16D\n200 epochs"
    ]

    for col, title in enumerate(column_titles):
        axes[0, col].set_title(
            title,
            fontsize=9,
            fontweight="bold"
        )

    # Reconstruct all four samples
    for row, (sample_id, position) in enumerate(
        zip(sample_ids, positions)
    ):

        original = X_test[position].unsqueeze(0).to(device)

        axes[row, 0].imshow(
            original.cpu().numpy().reshape(8, 8),
            cmap="gray",
            vmin=0,
            vmax=1
        )

        axes[row, 0].set_ylabel(
            f"Sample {sample_id}",
            fontsize=11,
            fontweight="bold"
        )

        col = 1

        for experiment_name, checkpoint_type in experiments:

            for latent_dim in latent_dimensions:

                model = models[
                    (checkpoint_type, latent_dim)
                ]

                with torch.no_grad():
                    reconstructed = model(original)

                mse = (
                    (reconstructed - original) ** 2
                ).mean().item()

                axes[row, col].imshow(
                    reconstructed.cpu().numpy().reshape(8, 8),
                    cmap="gray",
                    vmin=0,
                    vmax=1
                )

                axes[row, col].set_xlabel(
                    f"MSE: {mse:.4f}",
                    fontsize=8
                )

                col += 1

    # Remove axes and ticks
    for ax in axes.flat:
        ax.set_xticks([])
        ax.set_yticks([])

    # Add experiment group headings
    fig.suptitle(
        "Autoencoder Reconstruction Comparison: "
        "30 vs 100 vs 200 Epochs",
        fontsize=16,
        fontweight="bold"
    )

    plt.tight_layout(rect=[0, 0, 1, 0.95])

    output_path = (
        figure_dir / "all_experiments_reconstruction_comparison.png"
    )

    plt.savefig(
        output_path,
        dpi=300,
        bbox_inches="tight"
    )

    plt.show()

    print("\nFinal visualization saved:")
    print(output_path)


if __name__ == "__main__":
    visualize_all_experiments()
