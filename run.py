"""Main entry point for microHAR Phase 1 experiments.

Usage:
    python run.py --model mlp --dataset uci_har
    python run.py --model random_forest --dataset pamap2
    python run.py --config configs/default.yaml --model mlp --dataset uci_har
"""

import argparse
import os
import random
from typing import Dict, List

import numpy as np
import torch
import yaml
from sklearn.model_selection import GroupKFold

from src.data import DATASET_LOADERS
from src.data.preprocessing import prepare_fold_data
from src.models import create_model, is_classical
from src.engine.trainer import train_model
from src.engine.classical import train_classical
from src.engine.profiler import profile_model
from src.utils.logger import ResultsLogger, summarize_results


# ── Dataset-specific flags ──────────────────────────────────────────────────
# UCI HAR is pre-windowed; all others need sliding window.
PRE_WINDOWED = {"uci_har"}


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def load_config(path: str) -> dict:
    with open(path, "r") as f:
        return yaml.safe_load(f)


def run_experiment(
    model_name: str,
    dataset_name: str,
    config: dict,
):
    seed = config.get("seed", 42)
    set_seed(seed)

    data_cfg = config.get("data", {})
    train_cfg = config.get("training", {})
    cv_cfg = config.get("cv", {})
    results_cfg = config.get("results", {})

    datasets_dir = data_cfg.get("datasets_dir", "./datasets")
    window_size = data_cfg.get("window_size", 128)
    stride = data_cfg.get("stride", 64)
    n_folds = cv_cfg.get("n_folds", 5)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    # ── Load dataset ────────────────────────────────────────────────────────
    print(f"\nLoading dataset: {dataset_name}")
    loader_fn = DATASET_LOADERS[dataset_name]
    har_data = loader_fn(datasets_dir)
    print(
        f"  Subjects: {len(har_data.subjects)} | "
        f"Classes: {har_data.num_classes} | "
        f"Channels: {har_data.num_channels} | "
        f"Hz: {har_data.sampling_rate}"
    )

    pre_windowed = dataset_name in PRE_WINDOWED

    # ── Subject-grouped K-fold ──────────────────────────────────────────────
    # We need a flat array of subject IDs aligned with segments for GroupKFold.
    all_subjects = np.array(har_data.subjects)
    unique_subjects = sorted(set(all_subjects.tolist()))

    gkf = GroupKFold(n_splits=n_folds)
    # GroupKFold needs X, y, groups — we use dummy X/y, groups = subject IDs.
    dummy_X = np.arange(len(unique_subjects))
    dummy_y = np.zeros(len(unique_subjects))
    groups = np.array(unique_subjects)

    logger = ResultsLogger(
        output_dir=results_cfg.get("output_dir", "./results"),
        csv_file=results_cfg.get("csv_file", "results.csv"),
    )

    # Remove old results for this model+dataset before logging new ones
    logger.remove_existing(model_name, dataset_name)

    fold_metrics: List[Dict[str, float]] = []

    for fold, (train_idx, test_idx) in enumerate(
        gkf.split(dummy_X, dummy_y, groups), start=1
    ):
        train_subjects = [unique_subjects[i] for i in train_idx]
        test_subjects = [unique_subjects[i] for i in test_idx]

        # Protocol v2: deterministic inner validation split for early stopping.
        # Every 5th training subject (~20%), subject-grouped; identical across
        # seeds and models because GroupKFold and this rule are deterministic.
        # training.val_split: false disables the carve-out (fixed-epoch mode).
        use_val_split = train_cfg.get("val_split", True)
        if use_val_split:
            val_subjects = sorted(train_subjects)[::5]
            inner_train_subjects = [
                s for s in sorted(train_subjects) if s not in set(val_subjects)
            ]
        else:
            val_subjects = []
            inner_train_subjects = sorted(train_subjects)

        print(f"\n{'='*60}")
        print(f"Fold {fold}/{n_folds}")
        print(f"  Train subjects: {inner_train_subjects}")
        print(f"  Val   subjects: {val_subjects}")
        print(f"  Test  subjects: {test_subjects}")

        # ── Train & evaluate ────────────────────────────────────────────────
        if is_classical(model_name):
            # No epoch selection → no leakage; classical models use the full
            # training partition.
            train_windows, train_labels, test_windows, test_labels = prepare_fold_data(
                har_data,
                train_subjects,
                test_subjects,
                window_size=window_size,
                stride=stride,
                pre_windowed=pre_windowed,
            )
            print(f"  Training classical model: {model_name}")
            metrics = train_classical(
                model_name, train_windows, train_labels, test_windows, test_labels
            )
            efficiency = {"params_k": "", "size_kb": "", "latency_ms": "", "energy_uj": ""}
        else:
            # Windows + normalization from inner-train statistics only.
            train_windows, train_labels, test_windows, test_labels = prepare_fold_data(
                har_data,
                inner_train_subjects,
                test_subjects,
                window_size=window_size,
                stride=stride,
                pre_windowed=pre_windowed,
            )
            if use_val_split:
                _, _, val_windows, val_labels = prepare_fold_data(
                    har_data,
                    inner_train_subjects,
                    val_subjects,
                    window_size=window_size,
                    stride=stride,
                    pre_windowed=pre_windowed,
                )
            else:
                val_windows, val_labels = None, None
            print(
                f"  Train windows: {train_windows.shape} | "
                f"Val windows: {val_windows.shape if val_windows is not None else '(none)'} | "
                f"Test windows: {test_windows.shape}"
            )
            model = create_model(
                model_name,
                num_channels=har_data.num_channels,
                window_size=window_size,
                num_classes=har_data.num_classes,
            )
            print(f"  Training DL model: {model_name}")
            model, metrics = train_model(
                model, train_windows, train_labels,
                test_windows, test_labels, train_cfg, device,
                val_windows=val_windows, val_labels=val_labels,
            )

            # Profile only on fold 1
            if fold == 1:
                efficiency = profile_model(
                    model,
                    num_channels=har_data.num_channels,
                    window_size=window_size,
                    device=device,
                )
            else:
                efficiency = fold_metrics[0].get("_efficiency", {})

        print(
            f"  Results: wf1={metrics['weighted_f1']:.4f} "
            f"acc={metrics['accuracy']:.4f} mf1={metrics['macro_f1']:.4f}"
        )

        metrics["_efficiency"] = efficiency
        fold_metrics.append(metrics)

        logger.log_fold_results(
            model_name=model_name,
            dataset_name=dataset_name,
            fold=fold,
            metrics=metrics,
            efficiency=efficiency,
        )

    # ── Summary ─────────────────────────────────────────────────────────────
    print(f"\n{'='*60}")
    print(f"Summary: {model_name} on {dataset_name}")
    for key in ["weighted_f1", "accuracy", "macro_f1"]:
        vals = [m[key] for m in fold_metrics]
        print(f"  {key}: {np.mean(vals):.4f} +/- {np.std(vals):.4f}")
    print()


def main():
    parser = argparse.ArgumentParser(description="microHAR Phase 1 Baselines")
    parser.add_argument(
        "--config",
        type=str,
        default="configs/default.yaml",
        help="Path to YAML config file",
    )
    parser.add_argument(
        "--model",
        type=str,
        required=True,
        help="Model name (e.g., mlp, random_forest, lstm, ...)",
    )
    parser.add_argument(
        "--dataset",
        type=str,
        required=True,
        choices=list(DATASET_LOADERS.keys()),
        help="Dataset name",
    )
    parser.add_argument(
        "--summarize",
        action="store_true",
        help="Print summary of all results and exit",
    )
    args = parser.parse_args()

    config = load_config(args.config)

    if args.summarize:
        results_cfg = config.get("results", {})
        summarize_results(
            results_cfg.get("output_dir", "./results"),
            results_cfg.get("csv_file", "results.csv"),
        )
        return

    print(f"Config: {args.config}")
    print(f"Model:  {args.model}")
    print(f"Dataset: {args.dataset}")

    run_experiment(args.model, args.dataset, config)


if __name__ == "__main__":
    main()
