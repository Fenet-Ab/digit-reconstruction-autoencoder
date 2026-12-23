
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path


def create_final_comparison():

    results_dir = Path("outputs/results")
    figures_dir = Path("outputs/figures")

    figures_dir.mkdir(parents=True, exist_ok=True)

    # Load the three experiment results
    baseline = pd.read_csv(
        results_dir / "test_mse_comparison.csv"
    )

    extended_100 = pd.read_csv(
        results_dir / "extended_test_mse_comparison.csv"
    )

    extended_200 = pd.read_csv(
        results_dir / "final_200_epoch_results.csv"
    )

    # Keep only the columns needed for test comparison
    baseline = baseline[["latent_dim", "test_mse"]].rename(
        columns={"test_mse": "test_mse_30_epochs"}
    )

    extended_100 = extended_100[
        ["latent_dim", "test_mse"]
    ].rename(
        columns={"test_mse": "test_mse_100_epochs"}
    )

    extended_200 = extended_200[
        ["latent_dim", "test_mse"]
    ].rename(
        columns={"test_mse": "test_mse_200_epochs"}
    )

    # Combine all results
    comparison = baseline.merge(
        extended_100,
        on="latent_dim"
    ).merge(
        extended_200,
        on="latent_dim"
    )

    # Calculate total improvement compared with baseline
    comparison["improvement_percent"] = (
        (
            comparison["test_mse_30_epochs"]
            - comparison["test_mse_200_epochs"]
        )
        / comparison["test_mse_30_epochs"]
    ) * 100

    comparison = comparison.sort_values("latent_dim")

    # Save consolidated CSV
    csv_path = results_dir / "final_comparison.csv"

    comparison.to_csv(csv_path, index=False)

    print("\nFINAL CONSOLIDATED TEST RESULTS")
    print("=" * 75)
    print(comparison.to_string(index=False, float_format="%.6f"))
    print(f"\nSaved CSV: {csv_path}")

    # Create comparison chart
    epochs = [30, 100, 200]

    plt.figure(figsize=(9, 6))

    for _, row in comparison.iterrows():

        mse_values = [
            row["test_mse_30_epochs"],
            row["test_mse_100_epochs"],
            row["test_mse_200_epochs"]
        ]

        plt.plot(
            epochs,
            mse_values,
            marker="o",
            linewidth=2,
            markersize=7,
            label=f'{int(row["latent_dim"])}D'
        )

    plt.title(
        "Test Reconstruction Error Across Training Durations",
        fontsize=13
    )

    plt.xlabel("Training Epochs")
    plt.ylabel("Test Mean Squared Error (MSE)")

    plt.xticks(epochs)
    plt.grid(True, alpha=0.3)
    plt.legend(title="Latent Dimension")

    plt.tight_layout()

    figure_path = figures_dir / "final_comparison.png"

    plt.savefig(
        figure_path,
        dpi=300,
        bbox_inches="tight"
    )

    plt.show()

    print(f"Saved figure: {figure_path}")


if __name__ == "__main__":
    create_final_comparison()
