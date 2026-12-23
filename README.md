# How Small Can the Representation Be?

A fully connected PyTorch autoencoder project comparing three latent bottleneck sizes (**2D, 8D, and 16D**) on 8×8 handwritten digits without digit labels. The primary assignment comparison uses **30 epochs** (`seed = 42`), and extended-training follow-ups run **100** and **200 epochs** under the same architecture, optimizer, learning rate, and data shuffle order.

---

## 1. How the Project Is Implemented

1. **Dataset verification (`src/inspect_dataset.py`)**
   Checks `data/digits_autoencoder.csv` for exact shape (`1,797 × 66`), column names/order, partition counts (`train = 1,257`, `validation = 270`, `test = 270`), unique `sample_id`, zero missing values, and integer pixel intensities in `[0, 16]`.
2. **Preprocessing & DataLoaders (`src/data_loader.py`)**
   Removes metadata (`sample_id`, `split`), converts `pixel_00`–`pixel_63` to `float32`, divides by `16.0` to normalize into `[0, 1]`, and builds PyTorch `DataLoader` objects. Training batches are shuffled using a dedicated seeded `torch.Generator` so every experiment receives the exact same shuffle order; validation and test loaders are never shuffled.
3. **Autoencoder model (`src/model.py`)**
   A symmetric fully connected network:
   - Encoder: `64 → Linear(32) → ReLU → Linear(16) → ReLU → Linear(k)`
   - Decoder: `k → Linear(16) → ReLU → Linear(32) → ReLU → Linear(64) → Sigmoid`
   - Trainable parameters: **2D = 5,346**, **8D = 5,544**, **16D = 5,808**.
   - Linear bottleneck leaves latent coordinates unconstrained; `Sigmoid` keeps reconstructed pixels in `[0, 1]`.
4. **Controlled training & checkpointing (`experiments/config.py`, `experiments/train.py`)**
   All models train from scratch with `nn.MSELoss()`, `Adam(lr=0.001)`, `batch_size=64`, and `seed=42`. Each batch runs `zero_grad() → forward → MSELoss → backward() → optimizer.step()`. Each epoch logs sample-weighted train and validation MSE to CSV and saves the checkpoint only on strictly lower validation loss (`<`, so the earliest epoch wins ties).
5. **Extended training follow-ups (`experiments/improvement_experiments.py`, `experiments/improvement_experiments_2.py`)**
   Reuses `train_autoencoder()` with identical seed and settings for **100** and **200 epochs** to test whether the 30-epoch models were still underfitting.
6. **Unified evaluation (`experiments/evaluate.py`)**
   Loads all **9** saved checkpoints (`2D/8D/16D × 30/100/200 epochs`), computes per-image and aggregate held-out test MSE across all 270 test images, selects the required reference IDs (`5, 13`) and worst 2D failure IDs (`141, 1572`) from the 30-epoch 2D model, and writes individual and summary CSVs.
7. **Consolidated comparison & visualization (`experiments/create_final_results.py`, `experiments/visualize_all_experiments.py`)**
   - `create_final_results.py` merges 30-, 100-, and 200-epoch test MSE summaries into `final_comparison.csv` and plots MSE vs. epoch count (`final_comparison.png`).
   - `visualize_all_experiments.py` renders all 9 trained models side-by-side against the originals for samples `5, 13, 141, 1572` using a fixed grayscale range (`vmin=0, vmax=1`) into `all_experiments_reconstruction_comparison.png`.

---

## 2. Execution Flow Diagram

```text
data/digits_autoencoder.csv (1,797 × 66, no labels)
  │
  ▼
src/inspect_dataset.py        ── Verify shape, splits, IDs, NaNs, pixel range [0, 16]
  │
  ▼
src/data_loader.py            ── Normalize pixels (/ 16.0 -> [0, 1]), build DataLoaders
  │
  ▼
src/model.py                  ── Define symmetric FC Autoencoder (64-32-16-k-16-32-64)
  │
  ▼
experiments/config.py         ── Shared seed (42), batch (64), lr (0.001), k=[2, 8, 16]
  │
  ▼
Training (uses experiments/train.py)
  ├── experiments/train.py                    ── 30 epochs  -> autoencoder_{k}d.pth & history_{k}d.csv
  ├── experiments/improvement_experiments.py  ── 100 epochs -> autoencoder_{k}d_extended_100_epochs.pth & history CSV
  └── experiments/improvement_experiments_2.py ─ 200 epochs -> autoencoder_{k}d_extended_200_epochs.pth & history CSV
  │
  ▼
experiments/evaluate.py                       ── Evaluates all 9 checkpoints on held-out test set
  │                                              Writes per-budget CSVs, all_experiments_*.csv,
  │                                              selected_test_samples.csv, final_comparison.csv
  ▼
Summary & Visualization
  ├── experiments/create_final_results.py     ── Rebuilds final_comparison.csv & plots final_comparison.png
  └── experiments/visualize_all_experiments.py ─ Plots 4 × 10 grid: all_experiments_reconstruction_comparison.png
```

---

## 3. Project Structure & Role of Every File

```text
autoencoder-assignment/
├── data/
│   └── digits_autoencoder.csv          # Supplied dataset (1,797 images, metadata + 64 pixels)
├── src/
│   ├── __init__.py                     # Marks src/ as a Python package
│   ├── inspect_dataset.py              # Standalone dataset integrity & range checker
│   ├── data_loader.py                  # Loads CSV, normalizes to [0, 1], creates DataLoaders
│   └── model.py                        # Autoencoder class, count_parameters(), architecture test
├── experiments/
│   ├── config.py                       # Global hyperparameters & set_seed()
│   ├── train.py                        # Core train/val/checkpoint loop; runs 30-epoch baseline
│   ├── improvement_experiments.py      # Runs 100-epoch training for k = 2, 8, 16
│   ├── improvement_experiments_2.py    # Runs 200-epoch training for k = 2, 8, 16
│   ├── evaluate.py                     # Unified evaluation for all 9 checkpoints (30/100/200 ep)
│   ├── create_final_results.py         # Consolidated 30/100/200 CSV + line chart (final_comparison.png)
│   └── visualize_all_experiments.py    # 4×10 grid comparing all 9 models on IDs 5, 13, 141, 1572
├── outputs/
│   ├── checkpoints/                    # 9 saved PyTorch model checkpoints (.pth)
│   ├── results/                        # 22 CSV files (histories, per-image & summary MSE)
│   └── figures/                        # 12 PNG figures (curves, comparisons & reconstructions)
├── report/
│   ├── report.md                       # Written ~2-page report with results & failure analyses
│   └── slides_outline.md               # 5-slide presentation outline
├── main.py                             # End-to-end runner (inspect -> train -> evaluate -> compare -> visualize)
├── run_all_epochs.py                   # Extended multi-epoch runner (+ extra grouped bar, 200-ep curves & tidy CSV)
├── requirements.txt                    # Pinned direct dependencies
└── README.md                           # This file
```

### Detailed Role of Each Python File

| File | Role |
| :--- | :--- |
| `src/__init__.py` | Empty package marker so `from src...` imports work. |
| `src/inspect_dataset.py` | Verifies CSV existence, columns, `1257/270/270` splits, zero NaNs, unique `sample_id`, and integer pixels in `[0, 16]`; prints summary statistics. |
| `src/data_loader.py` | `load_and_preprocess()` returns normalized `float32` tensors `(X_train, X_val, X_test, test_ids)`. `create_dataloaders()` builds DataLoaders with optional `batch_size` and seeded `train_generator`. |
| `src/model.py` | Defines `Autoencoder(latent_dim)` (`64-32-16-k-16-32-64`) and `count_parameters(model)`. Running directly tests output shapes and `[0, 1]` range for `k = 2, 8, 16`. |
| `experiments/config.py` | Holds `RANDOM_SEED=42`, `EPOCHS=30`, `BATCH_SIZE=64`, `LEARNING_RATE=0.001`, `LATENT_DIMENSIONS=[2, 8, 16]`, and `set_seed()`. |
| `experiments/train.py` | Contains `train_one_epoch()` (forward, MSE, `loss.backward()`, `Adam.step()`), `validate_one_epoch()` (`torch.no_grad()`), and `train_autoencoder()`. Running directly trains the **30-epoch** baseline (`autoencoder_{k}d.pth`, `history_{k}d.csv`). |
| `experiments/improvement_experiments.py` | Calls `train_autoencoder(..., epochs=100, experiment_name="extended_100_epochs")` for `k = 2, 8, 16`. |
| `experiments/improvement_experiments_2.py` | Calls `train_autoencoder(..., epochs=200, experiment_name="extended_200_epochs")` for `k = 2, 8, 16`. |
| `experiments/evaluate.py` | Evaluates all **9** checkpoints (`30/100/200 epochs × 2D/8D/16D`) on the held-out test set, records per-image and average MSE, identifies IDs `5, 13, 141, 1572`, and saves consolidated CSVs. |
| `experiments/create_final_results.py` | Reads the 30-, 100-, and 200-epoch summary CSVs, writes `final_comparison.csv` (including 30→200 % improvement), and saves `final_comparison.png`. |
| `experiments/visualize_all_experiments.py` | Loads all 9 checkpoints and generates `all_experiments_reconstruction_comparison.png` (4 sample rows × 10 columns, shared `vmin=0, vmax=1`). |
| `main.py` | Updated end-to-end runner wired to `inspect_dataset.py`, `train.py` (30/100/200 epochs), `evaluate.py`, `create_final_results.py`, and `visualize_all_experiments.py`. Supports `--evaluate-only`. |
| `run_all_epochs.py` | Updated multi-epoch runner: runs the same core flow as `main.py` and additionally generates `all_epochs_comparison.csv`, `all_epochs_test_mse.png`, `all_epochs_training_curves.png`, and `all_epochs_reconstruction_comparison.png`. Supports `--evaluate-only`. |

---

## 4. How to Run on Your PC

A **CPU is sufficient** (no GPU required).

### Step 1: Set up the environment

**Linux / macOS:**
```bash
cd autoencoder-assignment
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

**Windows (PowerShell):**
```powershell
cd autoencoder-assignment
python -m venv venv
venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

### Step 2: Confirm the dataset path

Place the supplied CSV at:
```text
data/digits_autoencoder.csv
```

### Step 3: Run the project

#### Option A — Single command (full pipeline: 30, 100, and 200 epochs)
```bash
python main.py
```

#### Option B — Fast re-run using already-saved checkpoints (no retraining)
```bash
python main.py --evaluate-only
```

#### Option C — Run individual steps one at a time

```bash
# 1. Verify dataset, preprocessing, and model architecture
python -m src.inspect_dataset
python -m src.data_loader
python -m src.model

# 2. Train all three budgets (from scratch, seed 42)
python -m experiments.train                      # 30 epochs  (primary baseline)
python -m experiments.improvement_experiments    # 100 epochs (follow-up)
python -m experiments.improvement_experiments_2  # 200 epochs (follow-up)

# 3. Evaluate all 9 checkpoints on the held-out test set
python -m experiments.evaluate

# 4. Build final comparison CSV/chart & 4×10 reconstruction grid
python -m experiments.create_final_results
python -m experiments.visualize_all_experiments
```

> **Headless / no-GUI tip:** `create_final_results.py` and `visualize_all_experiments.py` call `plt.show()`. On a server or terminal without a display, run with `MPLBACKEND=Agg python -m ...` so PNGs save without blocking.

> **Multi-epoch comparison extras:** Run `python run_all_epochs.py` (or `python run_all_epochs.py --evaluate-only`) if you also want to regenerate `all_epochs_comparison.csv`, `all_epochs_test_mse.png`, `all_epochs_training_curves.png`, and `all_epochs_reconstruction_comparison.png`.

---

## 5. Where Results & Outputs Are Saved

All generated files live under `outputs/`. Open `.csv` files in VS Code/Excel/pandas and `.png` files in any image viewer.

### Checkpoints — `outputs/checkpoints/` (9 files)
- `autoencoder_{2,8,16}d.pth` — 30-epoch primary baseline
- `autoencoder_{2,8,16}d_extended_100_epochs.pth` — 100-epoch follow-up
- `autoencoder_{2,8,16}d_extended_200_epochs.pth` — 200-epoch follow-up

Each `.pth` stores `latent_dim`, `epoch`, `model_state_dict`, `optimizer_state_dict`, `validation_loss`, and `random_seed`.

### Tables — `outputs/results/` (22 CSV files)

| File | Description |
| :--- | :--- |
| **`test_mse_comparison.csv`** | 30-epoch summary (`experiment`, `latent_dim`, `best_epoch`, `validation_mse`, `test_mse`) |
| `extended_test_mse_comparison.csv` | 100-epoch summary |
| `final_200_epoch_results.csv` | 200-epoch summary |
| **`all_experiments_summary.csv`** | Combined summary of all 9 models (30 / 100 / 200 epochs) |
| **`final_comparison.csv`** | Side-by-side 30 / 100 / 200 test MSE & % improvement |
| `all_experiments_individual_test_mse.csv` | Per-image test MSE across all 9 models × 270 test images |
| `extended_individual_test_mse.csv` | Per-image test MSE (100 epochs) |
| `final_200_epoch_individual_test_mse.csv` | Per-image test MSE (200 epochs) |
| `selected_test_samples.csv` | Fixed comparison IDs: `5, 13` (smallest) and `141, 1572` (worst 2D) |
| `history_{2,8,16}d.csv` | Per-epoch train & validation loss (30 epochs) |
| `history_{2,8,16}d_extended_100_epochs.csv` | Per-epoch train & validation loss (100 epochs) |
| `history_{2,8,16}d_extended_200_epochs.csv` | Per-epoch train & validation loss (200 epochs) |
| `final_results.csv`, `individual_test_mse.csv`, `baseline_vs_extended_comparison.csv`, `all_epochs_comparison.csv` | Earlier saved snapshots from previous script versions (safe to keep as reference) |

### Figures — `outputs/figures/` (12 PNG files)

| File | What it shows |
| :--- | :--- |
| **`all_experiments_reconstruction_comparison.png`** | **Current main visual:** 4×10 grid (`5, 13, 141, 1572` × Original + 9 models) |
| **`final_comparison.png`** | **Current summary chart:** test MSE vs. training epochs (30, 100, 200) for 2D, 8D, 16D |
| `training_curves.png` | 30-epoch train & validation loss curves |
| `test_mse_comparison.png` | 30-epoch test MSE bar chart |
| `reconstruction_comparison.png` | 30-epoch original vs. 2D/8D/16D reconstructions |
| `baseline_vs_extended_reconstruction.png` | 30- vs. 100-epoch reconstructions |
| `final_reconstruction_comparison.png` | 200-epoch original vs. 2D/8D/16D reconstructions |
| `all_epochs_test_mse.png` | Grouped bar chart (30 / 100 / 200 epochs) |
| `all_epochs_training_curves.png` | 0–200 epoch loss curves with 30 & 100 epoch markers |
| `all_epochs_reconstruction_comparison.png` | Alternate 4×10 reconstruction grid across all budgets |
| `original_images.png` | Sample raw 8×8 digits |
| `8d_extended_training.png` | 8D extended-training diagnostic plot |

### Quick Terminal Commands to View Results

```bash
cat outputs/results/all_experiments_summary.csv
cat outputs/results/final_comparison.csv
ls outputs/figures/
```

---

## 6. Key Settings, Versions & Protocol Note

- **Config (`experiments/config.py`):** `seed = 42`, `batch_size = 64`, `lr = 0.001`, `Adam`, `MSELoss`, `latent_dims = [2, 8, 16]`, primary `epochs = 30`.
- **Pinned dependencies (`requirements.txt`, Python `3.12.3`):** `torch==2.16.0`, `numpy==2.5.5`, `pandas==3.1.2`, `matplotlib==3.11.2`, and optional `scikit-learn==1.10.0`.
- **Assignment protocol note:** Present the **30-epoch** run as the primary frozen comparison; present the **100- and 200-epoch** runs clearly as extended-training follow-ups.

---

## 7. References & AI Assistance

- scikit-learn Digits dataset (`digits_autoencoder.csv`)
- PyTorch Optimization Tutorial (`nn.MSELoss`, `torch.optim.Adam`, `DataLoader`)
- **AI assistance disclosure:** *(Edit this note to accurately state how AI tools were used, following your course policy.)*
