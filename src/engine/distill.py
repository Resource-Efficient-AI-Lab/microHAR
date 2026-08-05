"""Knowledge distillation training.

Standard Hinton-style soft-label distillation:
  loss = alpha * CE(student, hard_label) + (1-alpha) * T^2 * KL(student/T, teacher/T)

T (temperature) softens the teacher's distribution to expose dark knowledge
in the non-argmax probabilities. Higher T = smoother distribution.
alpha balances task loss vs distillation loss; lower = more weight on teacher.
"""

from typing import Dict, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingWarmRestarts
from torch.utils.data import DataLoader

from ..data.base import WindowedHARDataset
from .evaluator import compute_metrics


class DistillationLoss(nn.Module):
    """Combined CE + KL distillation loss."""

    def __init__(self, T: float = 3.0, alpha: float = 0.5):
        super().__init__()
        self.T = T
        self.alpha = alpha
        self.ce = nn.CrossEntropyLoss()

    def forward(
        self,
        student_logits: torch.Tensor,
        teacher_logits: torch.Tensor,
        labels: torch.Tensor,
    ) -> torch.Tensor:
        ce_loss = self.ce(student_logits, labels)
        # KL divergence between softened distributions
        kl_loss = F.kl_div(
            F.log_softmax(student_logits / self.T, dim=-1),
            F.softmax(teacher_logits / self.T, dim=-1),
            reduction="batchmean",
        ) * (self.T ** 2)
        return self.alpha * ce_loss + (1 - self.alpha) * kl_loss


def train_with_distillation(
    student: nn.Module,
    teacher: nn.Module,
    train_windows: np.ndarray,
    train_labels: np.ndarray,
    test_windows: np.ndarray,
    test_labels: np.ndarray,
    config: dict,
    device: torch.device,
    T: float = 3.0,
    alpha: float = 0.5,
    val_windows: np.ndarray = None,
    val_labels: np.ndarray = None,
) -> Tuple[nn.Module, Dict[str, float]]:
    """Train a student model with distillation from a frozen teacher.

    Mirrors train_model() from trainer.py but uses DistillationLoss.
    Teacher is set to eval mode and gradients disabled.

    Protocol v2: when val_windows/val_labels are provided, early stopping and
    checkpoint selection monitor the inner validation split and the test fold
    is scored once at the end; otherwise the legacy (leaky) test-monitored
    path runs and a warning is printed.
    """
    lr = config.get("lr", 1e-3)
    weight_decay = config.get("weight_decay", 1e-4)
    T_0 = config.get("T_0", 10)
    max_epochs = config.get("max_epochs", 100)
    patience = config.get("early_stopping_patience", 15)
    batch_size = config.get("batch_size", 128)

    train_ds = WindowedHARDataset(train_windows, train_labels)
    test_ds = WindowedHARDataset(test_windows, test_labels)
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False)

    use_val = val_windows is not None and val_labels is not None
    fixed_epochs = patience <= 0  # no monitoring/selection: train to max_epochs
    if fixed_epochs:
        monitor_loader = None
    elif use_val:
        val_ds = WindowedHARDataset(val_windows, val_labels)
        monitor_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False)
    else:
        print(
            "  WARNING: no validation split provided — KD early stopping is "
            "monitoring the TEST fold (legacy, leaky protocol)."
        )
        monitor_loader = test_loader

    student = student.to(device)
    teacher = teacher.to(device)
    teacher.eval()
    for p in teacher.parameters():
        p.requires_grad = False

    criterion = DistillationLoss(T=T, alpha=alpha)
    optimizer = AdamW(student.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = CosineAnnealingWarmRestarts(optimizer, T_0=T_0)

    best_metric = -1.0
    best_state = None
    best_metrics = {}
    epochs_no_improve = 0

    for epoch in range(1, max_epochs + 1):
        student.train()
        total_loss = 0.0
        n_batches = 0
        for windows, labels in train_loader:
            windows, labels = windows.to(device), labels.to(device)
            with torch.no_grad():
                teacher_logits = teacher(windows)
            optimizer.zero_grad()
            student_logits = student(windows)
            loss = criterion(student_logits, teacher_logits, labels)
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
            n_batches += 1
        scheduler.step(epoch)

        if fixed_epochs:
            if epoch % 10 == 0 or epoch == max_epochs:
                print(f"  KD Epoch {epoch:3d} | loss={total_loss / max(n_batches, 1):.4f}")
            continue

        # Eval on the monitored split (val under protocol v2)
        student.eval()
        preds, lbls = [], []
        with torch.no_grad():
            for windows, labels in monitor_loader:
                windows = windows.to(device)
                student_logits = student(windows)
                preds.append(student_logits.argmax(dim=1).cpu().numpy())
                lbls.append(labels.numpy())
        metrics = compute_metrics(np.concatenate(lbls), np.concatenate(preds))

        current = metrics["macro_f1"]
        if current > best_metric:
            best_metric = current
            best_state = {k: v.cpu().clone() for k, v in student.state_dict().items()}
            epochs_no_improve = 0
        else:
            epochs_no_improve += 1

        train_loss = total_loss / max(n_batches, 1)
        print(
            f"  KD Epoch {epoch:3d} | loss={train_loss:.4f} | "
            f"wf1={metrics['weighted_f1']:.4f} mf1={metrics['macro_f1']:.4f}"
            + (" *" if epochs_no_improve == 0 else "")
        )

        if epochs_no_improve >= patience:
            print(f"  Early stopping at epoch {epoch}")
            break

    if best_state is not None:
        student.load_state_dict(best_state)
    student = student.to(device)

    # Score the test fold once, on the restored best checkpoint
    student.eval()
    preds, lbls = [], []
    with torch.no_grad():
        for windows, labels in test_loader:
            windows = windows.to(device)
            student_logits = student(windows)
            preds.append(student_logits.argmax(dim=1).cpu().numpy())
            lbls.append(labels.numpy())
    best_metrics = compute_metrics(np.concatenate(lbls), np.concatenate(preds))
    if use_val:
        best_metrics["val_macro_f1"] = best_metric
    return student, best_metrics
