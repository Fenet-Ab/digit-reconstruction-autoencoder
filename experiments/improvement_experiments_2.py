
from experiments.train import train_autoencoder

if __name__ == "__main__":

    results = {}

    latent_dimensions = [2, 8, 16]

    for latent_dim in latent_dimensions:

        print("\n" + "=" * 55)
        print(f"FINAL IMPROVEMENT: {latent_dim}D AUTOENCODER")
        print("=" * 55)

        history, best_epoch, best_val_loss = train_autoencoder(
            latent_dim=latent_dim,
            epochs=200,
            batch_size=64,
            learning_rate=0.001,
            seed=42,
            experiment_name="extended_200_epochs"
        )

        results[latent_dim] = {
            "best_epoch": best_epoch,
            "best_validation_loss": best_val_loss
        }

    print("\nFINAL 200-EPOCH VALIDATION RESULTS")
    print("-" * 55)

    for latent_dim, result in results.items():
        print(
            f"{latent_dim}D | "
            f"Best epoch: {result['best_epoch']} | "
            f"Validation MSE: "
            f"{result['best_validation_loss']:.6f}"
        )
