
from pathlib import Path
import pandas as pd

from experiments.train import train_autoencoder



# EXPERIMENT: COMPARE LEARNING RATES


if __name__ == "__main__":

    results = []
    all_histories = []

    latent_dimensions = [2, 8, 16]
    learning_rates = [0.01, 0.001, 0.0001]

    epochs = 100
    batch_size = 64
    seed = 42

    for learning_rate in learning_rates:

        for latent_dim in latent_dimensions:

            experiment_name = (
                f"learning_rate_{str(learning_rate).replace('.', '_')}"
            )

            print("\n" + "=" * 60)
            print(
                f"Latent dimension: {latent_dim} | "
                f"Learning rate: {learning_rate}"
            )
            print("=" * 60)

            history, best_epoch, best_val_loss = train_autoencoder(
                latent_dim=latent_dim,
                epochs=epochs,
                batch_size=batch_size,
                learning_rate=learning_rate,
                seed=seed,
                experiment_name=experiment_name
            )

            # Save summary for this experiment
            results.append({
                "latent_dim": latent_dim,
                "learning_rate": learning_rate,
                "epochs": epochs,
                "batch_size": batch_size,
                "best_epoch": best_epoch,
                "best_validation_loss": best_val_loss
            })

            # Save every epoch's training and validation loss
            for epoch, (train_loss, val_loss) in enumerate(
                zip(history["train_loss"], history["val_loss"]),
                start=1
            ):
                all_histories.append({
                    "latent_dim": latent_dim,
                    "learning_rate": learning_rate,
                    "epoch": epoch,
                    "train_loss": train_loss,
                    "validation_loss": val_loss
                })


    # SAVE RESULTS
 

    results_dir = Path("outputs/results")
    results_dir.mkdir(parents=True, exist_ok=True)

    summary_df = pd.DataFrame(results)

    summary_path = (
        results_dir / "learning_rate_comparison.csv"
    )
    summary_df.to_csv(summary_path, index=False)

    history_df = pd.DataFrame(all_histories)

    history_path = (
        results_dir / "learning_rate_training_histories.csv"
    )
    history_df.to_csv(history_path, index=False)

   
    # FINAL SUMMARY
  

    print("\n" + "=" * 70)
    print("LEARNING RATE EXPERIMENT RESULTS")
    print("=" * 70)

    print(
        summary_df.sort_values(
            ["latent_dim", "best_validation_loss"]
        ).to_string(index=False)
    )

    print("\nSaved files:")
    print(summary_path)
    print(history_path)
