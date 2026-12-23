"""Run the full autoencoder pipeline matching the current project modules.

Usage:
    python main.py                 # Inspect, train (30/100/200 ep), evaluate, compare, visualize
    python main.py --evaluate-only # Reuse saved checkpoints to evaluate, compare, and visualize
"""

import sys

import matplotlib
matplotlib.use("Agg")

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


EXPERIMENT_BUDGETS = [
    (30, "baseline"),
    (100, "extended_100_epochs"),
    (200, "extended_200_epochs"),
]


def main(evaluate_only=False):
    print("\n[1/5] Inspecting dataset...")
    inspect_dataset()

    if not evaluate_only:
        print("\n[2/5] Training autoencoders (30, 100, and 200 epochs, seed 42)...")
        for epochs, experiment_name in EXPERIMENT_BUDGETS:
            print(f"\n--- {epochs} epochs ({experiment_name}) ---")
            for latent_dim in LATENT_DIMENSIONS:
                train_autoencoder(
                    latent_dim=latent_dim,
                    epochs=epochs,
                    batch_size=BATCH_SIZE,
                    learning_rate=LEARNING_RATE,
                    seed=RANDOM_SEED,
                    experiment_name=experiment_name,
                )
    else:
        print("\n[2/5] Skipping training (--evaluate-only); using saved checkpoints.")

    print("\n[3/5] Evaluating all 9 checkpoints on held-out test set...")
    evaluate_models()

    print("\n[4/5] Building consolidated comparison CSV and chart...")
    create_final_comparison()

    print("\n[5/5] Generating all-experiments reconstruction comparison grid...")
    visualize_all_experiments()

    print("\nAll steps completed successfully.")


if __name__ == "__main__":
    main(evaluate_only="--evaluate-only" in sys.argv)
