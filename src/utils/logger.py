"""CSV results logger."""

import csv
import os
from typing import Dict, List


COLUMNS = [
    "model",
    "dataset",
    "fold",
    "weighted_f1",
    "accuracy",
    "macro_f1",
    "params_k",
    "size_kb",
    "macs_k",
    "latency_ms",
    "latency_ms_std",
    "cpu_avg_pct",
    "ram_peak_mb",
    "gpu_util_pct",
    "gpu_mem_mb",
    "gpu_power_w",
    "gpu_power_w_std",
    "energy_uj",
    "energy_uj_std",
]


class ResultsLogger:
    """Append experiment results to a CSV file, deduplicating on rerun."""

    def __init__(self, output_dir: str, csv_file: str = "results.csv"):
        os.makedirs(output_dir, exist_ok=True)
        self.path = os.path.join(output_dir, csv_file)
        if not os.path.isfile(self.path):
            with open(self.path, "w", newline="") as f:
                writer = csv.DictWriter(f, fieldnames=COLUMNS)
                writer.writeheader()

    def _read_all(self) -> List[Dict]:
        rows = []
        if os.path.isfile(self.path):
            with open(self.path, "r", newline="") as f:
                reader = csv.DictReader(f)
                for r in reader:
                    rows.append(r)
        return rows

    def _write_all(self, rows: List[Dict]):
        with open(self.path, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=COLUMNS)
            writer.writeheader()
            for row in rows:
                writer.writerow({k: row.get(k, "") for k in COLUMNS})

    def remove_existing(self, model_name: str, dataset_name: str):
        """Remove all rows for a model+dataset combo before logging new results."""
        rows = self._read_all()
        rows = [r for r in rows if not (r["model"] == model_name and r["dataset"] == dataset_name)]
        self._write_all(rows)

    def log(self, row: Dict[str, float]):
        """Append one row to the CSV."""
        with open(self.path, "a", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=COLUMNS)
            writer.writerow({k: row.get(k, "") for k in COLUMNS})

    def log_fold_results(
        self,
        model_name: str,
        dataset_name: str,
        fold: int,
        metrics: Dict[str, float],
        efficiency: Dict[str, float],
    ):
        """Log results for one fold."""
        row = {
            "model": model_name,
            "dataset": dataset_name,
            "fold": fold,
            **metrics,
            **efficiency,
        }
        self.log(row)


def summarize_results(output_dir: str, csv_file: str = "results.csv"):
    """Read the per-fold CSV and print mean +/- std per model-dataset pair."""
    import numpy as np

    path = os.path.join(output_dir, csv_file)
    if not os.path.isfile(path):
        print("No results file found.")
        return

    rows: List[Dict] = []
    with open(path, "r") as f:
        reader = csv.DictReader(f)
        for r in reader:
            rows.append(r)

    # Group by (model, dataset)
    groups: Dict = {}
    for r in rows:
        key = (r["model"], r["dataset"])
        groups.setdefault(key, []).append(r)

    metric_keys = ["weighted_f1", "accuracy", "macro_f1"]

    print(f"\n{'Model':<25} {'Dataset':<15} ", end="")
    for mk in metric_keys:
        print(f"{mk:<20} ", end="")
    print()
    print("-" * 85)

    for (model, dataset), fold_rows in sorted(groups.items()):
        print(f"{model:<25} {dataset:<15} ", end="")
        for mk in metric_keys:
            vals = [float(r[mk]) for r in fold_rows if r[mk]]
            if vals:
                m, s = np.mean(vals), np.std(vals)
                print(f"{m:.4f} +/- {s:.4f}    ", end="")
            else:
                print(f"{'N/A':<20} ", end="")
        print()
