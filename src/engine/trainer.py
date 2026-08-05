"""DL training loop with early stopping.

Per the protocol:
- AdamW, lr=1e-3, weight_decay=1e-4
- CosineAnnealingWarmRestarts(T_0=10)
- Max 100 epochs, early stopping patience 15 on macro-F1
- Batch size 128, CrossEntropyLoss
"""

from typing import Dict, Tuple

import numpy as np
import torch
import torch.nn as nn
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingWarmRestarts
from torch.utils.data import DataLoader

from ..data.base import WindowedHARDataset
from .evaluator import compute_metrics


def train_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
) -> float:
    """Train for one epoch, return average loss."""
    model.train()
    total_loss = 0.0
    n_batches = 0

    for windows, labels in loader:
        windows, labels = windows.to(device), labels.to(device)
        optimizer.zero_grad()
        logits = model(windows)
        loss = criterion(logits, labels)
        loss.backward()
        optimizer.step()
        total_loss += loss.item()
        n_batches += 1

    return total_loss / max(n_batches, 1)


@torch.no_grad()
def evaluate(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
) -> Dict[str, float]:
    """Evaluate model, return metrics dict."""
    model.eval()
    all_preds, all_labels = [], []

    for windows, labels in loader:
        windows = windows.to(device)
        logits = model(windows)
        preds = logits.argmax(dim=1).cpu().numpy()
        all_preds.append(preds)
        all_labels.append(labels.numpy())

    y_pred = np.concatenate(all_preds)
    y_true = np.concatenate(all_labels)
    return compute_metrics(y_true, y_pred)


def train_model(
    model: nn.Module,
    train_windows: np.ndarray,
    train_labels: np.ndarray,
    test_windows: np.ndarray,
    test_labels: np.ndarray,
    config: dict,
    device: torch.device,
    val_windows: np.ndarray = None,
    val_labels: np.ndarray = None,
) -> Tuple[nn.Module, Dict[str, float]]:
    """Full training loop with early stopping.

    Protocol v2 (leak-free): when val_windows/val_labels are provided, early
    stopping and best-checkpoint selection monitor macro-F1 on that inner
    validation split; the test fold is evaluated exactly once, at the end,
    on the restored best-by-val checkpoint.

    Legacy path (val_windows is None) monitors the TEST fold — this selects
    the reporting epoch on test data and inflates results; kept only so old
    runs can be reproduced. A warning is printed when it is used.

    Returns the best model and its test metrics (plus best_epoch, and
    val_macro_f1 when a validation split is used).
    """
    lr = config.get("lr", 1e-3)
    weight_decay = config.get("weight_decay", 1e-4)
    T_0 = config.get("T_0", 10)
    max_epochs = config.get("max_epochs", 100)
    patience = config.get("early_stopping_patience", 15)
    batch_size = config.get("batch_size", 128)

    train_ds = WindowedHARDataset(train_windows, train_labels)
    test_ds = WindowedHARDataset(test_windows, test_labels)

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, drop_last=False)
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False)

    use_val = val_windows is not None and val_labels is not None
    fixed_epochs = patience <= 0  # no monitoring/selection: train to max_epochs
    if fixed_epochs:
        monitor_loader, monitor_name = None, "none"
    elif use_val:
        val_ds = WindowedHARDataset(val_windows, val_labels)
        val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False)
        monitor_loader, monitor_name = val_loader, "val"
    else:
        print(
            "  WARNING: no validation split provided — early stopping is "
            "monitoring the TEST fold (legacy, leaky protocol)."
        )
        monitor_loader, monitor_name = test_loader, "test"

    model = model.to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = CosineAnnealingWarmRestarts(optimizer, T_0=T_0)

    best_metric = -1.0
    best_state = None
    best_epoch = 0
    epochs_no_improve = 0

    for epoch in range(1, max_epochs + 1):
        train_loss = train_one_epoch(model, train_loader, criterion, optimizer, device)
        scheduler.step(epoch)

        if fixed_epochs:
            if epoch % 10 == 0 or epoch == max_epochs:
                print(f"  Epoch {epoch:3d} | loss={train_loss:.4f}")
            continue

        metrics = evaluate(model, monitor_loader, device)
        current = metrics["macro_f1"]

        if current > best_metric:
            best_metric = current
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            best_epoch = epoch
            epochs_no_improve = 0
        else:
            epochs_no_improve += 1

        print(
            f"  Epoch {epoch:3d} | loss={train_loss:.4f} | "
            f"{monitor_name}_wf1={metrics['weighted_f1']:.4f} "
            f"{monitor_name}_mf1={metrics['macro_f1']:.4f}"
            + (" *" if epochs_no_improve == 0 else "")
        )

        if epochs_no_improve >= patience:
            print(f"  Early stopping at epoch {epoch}")
            break

    # Restore best checkpoint (by monitored split), then score the test fold once
    if best_state is not None:
        model.load_state_dict(best_state)
    model = model.to(device)

    best_metrics = evaluate(model, test_loader, device)
    best_metrics["best_epoch"] = best_epoch
    if use_val:
        best_metrics["val_macro_f1"] = best_metric

    return model, best_metrics
