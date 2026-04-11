# microHAR

Benchmarking framework for Human Activity Recognition models on wearable sensor data.
Evaluates 30 models across 4 datasets on accuracy vs. efficiency trade-offs.

## Setup

```bash
python -m venv .venv
source .venv/Scripts/activate   # Windows
# source .venv/bin/activate     # Linux/Mac
pip install -r requirements.txt
```

## Datasets

Extract `datasets.zip` into the project root:

```bash
unzip datasets.zip -d datasets/
# Then extract each nested zip inside datasets/
```

Expected structure after extraction:
```
datasets/
├── UCI HAR Dataset/
├── PAMAP2_Dataset/
├── OpportunityUCIDataset/
└── wisdm-dataset/
```

## Usage

Run one model on one dataset (all 5 CV folds):

```bash
python run.py --model <model_name> --dataset <dataset_name>
```

**Datasets:** `uci_har`, `pamap2`, `opportunity`, `wisdm`

**Classical ML models:** `random_forest`, `xgboost`, `svm`

**DL models:** Any model registered with `@register_model` (see below)

### Examples

```bash
# Classical ML
python run.py --model random_forest --dataset uci_har
python run.py --model xgboost --dataset pamap2

# DL model
python run.py --model mlp --dataset uci_har

# Use a custom config
python run.py --config configs/default.yaml --model svm --dataset wisdm

# Print summary of all results
python run.py --model mlp --dataset uci_har --summarize
```

## Adding a New Model

Create a file in `src/models/` and register it:

```python
import torch.nn as nn
from src.models import register_model

@register_model("my_model")
class MyModel(nn.Module):
    def __init__(self, num_channels, window_size, num_classes, **kwargs):
        super().__init__()
        # Define layers...

    def forward(self, x):
        # x shape: (batch, window_size, num_channels)
        return logits
```

Then run: `python run.py --model my_model --dataset uci_har`

## Configuration

All training hyperparameters are in `configs/default.yaml`:

| Parameter | Value | Source |
|---|---|---|
| Optimizer | AdamW | Protocol |
| Learning rate | 1e-3 | Protocol |
| Scheduler | Cosine warm restarts (T0=10) | Protocol |
| Max epochs | 100 | Protocol |
| Early stopping | Patience 15 on macro-F1 | Protocol |
| Batch size | 128 | Protocol |
| Window size | 128 samples, stride 64 | Protocol |
| CV | 5-fold subject-grouped | Protocol |
| Seed | 42 | Protocol |

## Results

Results are saved per-fold to `results/results.csv` with columns:
`model, dataset, fold, weighted_f1, accuracy, macro_f1, params_k, size_kb, latency_ms, energy_uj`

Full results spreadsheet: https://docs.google.com/spreadsheets/d/14WLWHfR0YpHVpJu9rLMtB2Cn3AezAhS3BLuQsa5RgTw/edit?gid=35607188#gid=35607188

## Resources

- Datasets: https://www.dropbox.com/home/BU_MicroHAR/datasets
- Checkpoints (Phase 1): https://www.dropbox.com/home/BU_MicroHAR/checkpoints/baselines
