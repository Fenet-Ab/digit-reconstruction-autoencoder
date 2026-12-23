
from experiments.train import train_autoencoder


# ==========================================
# EXPERIMENT 1: EXTENDED TRAINING
# ==========================================

if __name__ == "__main__":

    results = {}

    latent_dimensions = [2, 8, 16]

    for latent_dim in latent_dimensions:

        history, best_epoch, best_val_loss = train_autoencoder(
            latent_dim=latent_dim,
            epochs=100,
            batch_size=64,
            learning_rate=0.001,
            seed=42,
            experiment_name="extended_100_epochs"
        )

        results[latent_dim] = {
            "best_epoch": best_epoch,
            "best_validation_loss": best_val_loss
        }

    # ======================================
    # FINAL SUMMARY
    # ======================================

    print("\n" + "=" * 60)
    print("EXTENDED TRAINING RESULTS")
    print("=" * 60)

    for latent_dim, result in results.items():

        print(
            f"{latent_dim}D | "
            f"Best epoch: {result['best_epoch']} | "
            f"Validation MSE: "
            f"{result['best_validation_loss']:.6f}"
        )
