"""Train a student model with knowledge distillation from a trained teacher.

For each CV fold:
  1. Train the teacher with normal CE loss
  2. Train the student with distillation loss using the trained teacher

Usage:
    python run_kd.py --teacher mlp_mixer --student microbi_convlstm --dataset uci_har
    python run_kd.py --teacher mlp_mixer --student tinier_tf --dataset uci_har --T 4 --alpha 0.3
"""

import argparse
import random
from typing import Dict, List

import numpy as np
import torch
import yaml
from sklearn.model_selection import GroupKFold

from src.data import DATASET_LOADERS
from src.data.preprocessing import prepare_fold_data
from src.engine.distill import train_with_distillation
from src.engine.profiler import profile_model
from src.engine.trainer import train_model
from src.models import create_model, is_classical
from src.utils.logger import ResultsLogger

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


def run_kd_experiment(teacher_name: str, student_name: str, dataset_name: str,
                      config: dict, T: float, alpha: float):
    if is_classical(teacher_name) or is_classical(student_name):
        raise ValueError("KD only works for DL models")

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
    print(f"Teacher: {teacher_name}, Student: {student_name}")
    print(f"KD: T={T}, alpha={alpha}")

    # Load dataset
    har = DATASET_LOADERS[dataset_name](datasets_dir)
    pre_windowed = dataset_name in PRE_WINDOWED

    unique_subjects = sorted(set(har.subjects))
    gkf = GroupKFold(n_splits=n_folds)
    dummy_X = np.arange(len(unique_subjects))
    dummy_y = np.zeros(len(unique_subjects))
    groups = np.array(unique_subjects)

    # Tag the run by combining teacher and student names
    run_name = f"kd_{student_name}_from_{teacher_name}"

    logger = ResultsLogger(
        output_dir=results_cfg.get("output_dir", "./results"),
        csv_file=results_cfg.get("csv_file", "results.csv"),
    )
    logger.remove_existing(run_name, dataset_name)

    fold_metrics: List[Dict[str, float]] = []
    efficiency_baseline = None

    for fold, (train_idx, test_idx) in enumerate(
        gkf.split(dummy_X, dummy_y, groups), start=1
    ):
        train_subjects = [unique_subjects[i] for i in train_idx]
        test_subjects = [unique_subjects[i] for i in test_idx]

        print(f"\n{'='*60}")
        print(f"Fold {fold}/{n_folds}")
        print(f"  Test subjects: {test_subjects}")

        train_w, train_l, test_w, test_l = prepare_fold_data(
            har, train_subjects, test_subjects,
            window_size=window_size, stride=stride, pre_windowed=pre_windowed,
        )

        # Step 1: Train teacher
        print(f"\n  --- Training TEACHER ({teacher_name}) ---")
        teacher = create_model(
            teacher_name, num_channels=har.num_channels,
            window_size=window_size, num_classes=har.num_classes,
        )
        teacher, teacher_metrics = train_model(
            teacher, train_w, train_l, test_w, test_l, train_cfg, device,
        )
        print(f"  Teacher final: wf1={teacher_metrics['weighted_f1']:.4f}")

        # Step 2: Train student with KD
        print(f"\n  --- Training STUDENT ({student_name}) with KD ---")
        student = create_model(
            student_name, num_channels=har.num_channels,
            window_size=window_size, num_classes=har.num_classes,
        )
        student, student_metrics = train_with_distillation(
            student, teacher, train_w, train_l, test_w, test_l,
            train_cfg, device, T=T, alpha=alpha,
        )
        print(f"  Student final: wf1={student_metrics['weighted_f1']:.4f}")

        # Profile student efficiency on fold 1
        if efficiency_baseline is None:
            efficiency_baseline = profile_model(
                student, num_channels=har.num_channels,
                window_size=window_size, device=device,
            )

        logger.log_fold_results(
            model_name=run_name, dataset_name=dataset_name, fold=fold,
            metrics=student_metrics, efficiency=efficiency_baseline,
        )
        fold_metrics.append(student_metrics)

    print(f"\n{'='*60}")
    print(f"Summary: {run_name} on {dataset_name}")
    for key in ["weighted_f1", "accuracy", "macro_f1"]:
        vals = [m[key] for m in fold_metrics]
        print(f"  {key}: {np.mean(vals):.4f} +/- {np.std(vals):.4f}")
    print()


def main():
    parser = argparse.ArgumentParser(description="Knowledge distillation training")
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--teacher", required=True, help="Teacher model name")
    parser.add_argument("--student", required=True, help="Student model name")
    parser.add_argument("--dataset", required=True, choices=list(DATASET_LOADERS.keys()))
    parser.add_argument("--T", type=float, default=3.0, help="Distillation temperature")
    parser.add_argument("--alpha", type=float, default=0.5,
                        help="Weight for hard-label CE (1-alpha for soft KL)")
    args = parser.parse_args()

    config = load_config(args.config)
    print(f"Config: {args.config}")
    run_kd_experiment(args.teacher, args.student, args.dataset, config, args.T, args.alpha)


if __name__ == "__main__":
    main()
