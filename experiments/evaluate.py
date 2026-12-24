
import torch
import pandas as pd
import numpy as np

from pathlib import Path

from src.model import Autoencoder
from src.data_loader import load_and_preprocess
from experiments.config import LATENT_DIMENSIONS


def evaluate_models():

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    print(f"Evaluation device: {device}")

    # Load the same held-out test set for every experiment
    _, _, X_test, test_ids = load_and_preprocess()
    X_test = X_test.to(device)

    results_dir = Path("outputs/results")
    checkpoint_dir = Path("outputs/checkpoints")

    results_dir.mkdir(parents=True, exist_ok=True)

    experiments = {
        "30_epochs": {
            "label": "30 epochs",
            "checkpoint_suffix": ""
        },
        "100_epochs": {
            "label": "100 epochs",
            "checkpoint_suffix": "_extended_100_epochs"
        },
        "200_epochs": {
            "label": "200 epochs",
            "checkpoint_suffix": "_extended_200_epochs"
        }
    }

    all_results = []
    all_summaries = []

    baseline_reconstructions = {}
    baseline_results = None

    # Evaluate all three training durations
    for experiment_name, settings in experiments.items():

        print("\n" + "=" * 65)
        print(f"EVALUATING {settings['label'].upper()}")
        print("=" * 65)

        experiment_results = []
        experiment_summaries = []

        for latent_dim in LATENT_DIMENSIONS:

            filename = (
                f"autoencoder_{latent_dim}d"
                f"{settings['checkpoint_suffix']}.pth"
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

            with torch.no_grad():
                reconstructed = model(X_test)

                # Average pixel errors within each image
                per_image_mse = (
                    (reconstructed - X_test) ** 2
                ).mean(dim=1)

                # Average over all test images
                test_mse = per_image_mse.mean().item()

            validation_mse = checkpoint["validation_loss"]
            best_epoch = checkpoint["epoch"]

            print(
                f"{latent_dim}D | "
                f"Best epoch: {best_epoch} | "
                f"Validation MSE: {validation_mse:.6f} | "
                f"Test MSE: {test_mse:.6f}"
            )

            summary_row = {
                "experiment": experiment_name,
                "latent_dim": latent_dim,
                "best_epoch": best_epoch,
                "validation_mse": validation_mse,
                "test_mse": test_mse
            }

            experiment_summaries.append(summary_row)
            all_summaries.append(summary_row)

            # Store every individual test image's error
            for sample_id, mse in zip(
                test_ids,
                per_image_mse.cpu().numpy()
            ):
                result_row = {
                    "experiment": experiment_name,
                    "sample_id": int(sample_id),
                    "latent_dim": latent_dim,
                    "reconstruction_mse": float(mse)
                }

                experiment_results.append(result_row)
                all_results.append(result_row)

            # Preserve baseline reconstructions for existing visualizations
            if experiment_name == "30_epochs":
                baseline_reconstructions[latent_dim] = (
                    reconstructed.cpu().numpy()
                )

        # Save individual experiment summaries
        summary_df = pd.DataFrame(experiment_summaries)

        if experiment_name == "30_epochs":
            summary_df.to_csv(
                results_dir / "test_mse_comparison.csv",
                index=False
            )

            baseline_results = pd.DataFrame(experiment_results)

        elif experiment_name == "100_epochs":
            summary_df.to_csv(
                results_dir / "extended_test_mse_comparison.csv",
                index=False
            )

            pd.DataFrame(experiment_results).to_csv(
                results_dir / "extended_individual_test_mse.csv",
                index=False
            )

        elif experiment_name == "200_epochs":
            summary_df.to_csv(
                results_dir / "final_200_epoch_results.csv",
                index=False
            )

            pd.DataFrame(experiment_results).to_csv(
                results_dir / "final_200_epoch_individual_test_mse.csv",
                index=False
            )

    # Save all individual errors together
    all_results_df = pd.DataFrame(all_results)

    all_results_df.to_csv(
        results_dir / "all_experiments_individual_test_mse.csv",
        index=False
    )

    # Save all summary results together
    all_summaries_df = pd.DataFrame(all_summaries)

    all_summaries_df.to_csv(
        results_dir / "all_experiments_summary.csv",
        index=False
    )

    # Identify the required samples using the original 2D model
    baseline_2d = all_results_df[
        (all_results_df["experiment"] == "30_epochs")
        & (all_results_df["latent_dim"] == 2)
    ]

    smallest_ids = sorted(int(x) for x in test_ids)[:2]

    worst_2d = baseline_2d.nlargest(
        2,
        "reconstruction_mse"
    )

    worst_ids = worst_2d["sample_id"].tolist()

    selected_ids = pd.DataFrame({
        "sample_id": smallest_ids + worst_ids,
        "selection_reason": (
            ["smallest_test_id"] * 2
            + ["worst_2d_reconstruction"] * 2
        )
    })

    selected_ids.to_csv(
        results_dir / "selected_test_samples.csv",
        index=False
    )

    # Build consolidated comparison across training durations
    comparison = all_summaries_df.pivot(
        index="latent_dim",
        columns="experiment",
        values="test_mse"
    ).reset_index()

    comparison = comparison.rename(columns={
        "30_epochs": "test_mse_30_epochs",
        "100_epochs": "test_mse_100_epochs",
        "200_epochs": "test_mse_200_epochs"
    })

    comparison["improvement_100_percent"] = (
        (
            comparison["test_mse_30_epochs"]
            - comparison["test_mse_100_epochs"]
        )
        / comparison["test_mse_30_epochs"]
    ) * 100

    comparison["improvement_200_percent"] = (
        (
            comparison["test_mse_30_epochs"]
            - comparison["test_mse_200_epochs"]
        )
        / comparison["test_mse_30_epochs"]
    ) * 100

    comparison = comparison.sort_values("latent_dim")

    comparison.to_csv(
        results_dir / "final_comparison.csv",
        index=False
    )

    print("\n" + "=" * 65)
    print("CONSOLIDATED TEST RESULTS")
    print("=" * 65)

    print(
        comparison.to_string(
            index=False,
            float_format="%.6f"
        )
    )

    print("\nTwo smallest test IDs:", smallest_ids)

    print("\nTwo highest-error samples from original 2D model:")
    print(
        worst_2d[
            ["sample_id", "reconstruction_mse"]
        ].to_string(index=False)
    )

    print("\nEvaluation completed successfully.")
    print(f"Results saved in: {results_dir}")

    # Preserve the return structure used by the original visualizer
    return (
        pd.DataFrame([
            {
                "latent_dim": latent_dim,
                "test_mse": (
                    baseline_results[ # type: ignore
                        baseline_results["latent_dim"] == latent_dim # type: ignore
                    ]["reconstruction_mse"].mean()
                )
            }
            for latent_dim in LATENT_DIMENSIONS
        ]),
        baseline_results,
        baseline_reconstructions,
        X_test.cpu().numpy(),
        test_ids
    )


if __name__ == "__main__":
    evaluate_models()
