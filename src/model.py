
import torch
import torch.nn as nn


class Autoencoder(nn.Module):

    def __init__(self, latent_dim):

        super().__init__()

        # =================================
        # Encoder
        # =================================

        self.encoder = nn.Sequential(

            nn.Linear(64, 32),

            nn.ReLU(),

            nn.Linear(32, 16),

            nn.ReLU(),

            nn.Linear(16, latent_dim)

        )

        # =================================
        # Decoder
        # =================================

        self.decoder = nn.Sequential(

            nn.Linear(latent_dim, 16),

            nn.ReLU(),

            nn.Linear(16, 32),

            nn.ReLU(),

            nn.Linear(32, 64),

            nn.Sigmoid()

        )

    def forward(self, x):

        # Compress input
        latent = self.encoder(x)

        # Reconstruct input
        reconstructed = self.decoder(latent)

        return reconstructed


# ==========================================
# Count trainable parameters
# ==========================================

def count_parameters(model):

    return sum(
        parameter.numel()
        for parameter in model.parameters()
        if parameter.requires_grad
    )


# ==========================================
# Test all three architectures
# ==========================================

if __name__ == "__main__":

    latent_dimensions = [2, 8, 16]

    dummy_input = torch.rand(64, 64)

    for dimension in latent_dimensions:

        model = Autoencoder(
            latent_dim=dimension
        )

        output = model(dummy_input)

        print("\n==============================")

        print(f"Latent dimension: {dimension}")

        print("Input shape:", dummy_input.shape)

        print("Output shape:", output.shape)

        print(
            "Trainable parameters:",
            count_parameters(model)
        )

        assert output.shape == dummy_input.shape

        assert output.min() >= 0

        assert output.max() <= 1

        print("Architecture test: PASSED")
