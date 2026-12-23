# experiments/config.py

import random
import numpy as np
import torch

# -----------------------------
# Experiment configuration
# -----------------------------

RANDOM_SEED = 42

EPOCHS = 30
BATCH_SIZE = 64
LEARNING_RATE = 0.001

LATENT_DIMENSIONS = [2, 8, 16]

LOSS_FUNCTION = "MSE"
OPTIMIZER = "Adam"


# -----------------------------
# Reproducibility
# -----------------------------

def set_seed(seed=RANDOM_SEED):
    """
    Set random seeds to make experiments
    as reproducible as possible.
    """

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


