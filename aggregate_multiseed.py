"""Aggregate multi-seed W-F1 results.

Reads results.csv (seed=42) and results_seed{123,456,789,2024}.csv, computes
per-model statistics in two flavors:

  1. Across-seeds: mean and std of per-seed-mean W-F1 (n=5)
     This captures seed-level reproducibility — what the paper should report.

  2. Pooled: mean and std of all (folds × seeds) W-F1 values (n=25)
     For comparison with the existing single-seed fold-level numbers.

Writes results/multiseed_summary.csv and prints a markdown table.
"""

from __future__ import annotations
import csv
import statistics
from collections import defaultdict
from pathlib import Path

SEEDS = {42: "results/results.csv"}
for s in [123, 456, 789, 2024]:
    SEEDS[s] = f"results/results_seed{s}.csv"

MODELS = [
    "tinier_tf_paa_lite_f2",
    "tinier_tf_paa_lite",
    "tinier_tf_paa_lite_b2",
    "tinier_tf_paa",
    "tinierhar",
    "tinier_tf",
    "microbi_convlstm",
    "tinier_tf_paa_fat32",
    "mlp_mixer",
]


def load_per_seed_per_fold() -> dict[str, dict[int, list[float]]]:
    """Returns: data[model][seed] = list of per-fold W-F1 (length 5)."""
    data: dict[str, dict[int, list[float]]] = defaultdict(lambda: defaultdict(list))
    for seed, path in SEEDS.items():
        p = Path(path)
        if not p.exists():
            print(f"WARN: missing {path}; skipping seed {seed}")
            continue
        with p.open(newline="") as f:
            for row in csv.DictReader(f):
                if row["dataset"] != "uci_har":
                    continue
                if row["model"] not in MODELS:
                    continue
                data[row["model"]][seed].append(float(row["weighted_f1"]))
    return data


def summarize(data: dict[str, dict[int, list[float]]]) -> list[dict]:
    summary = []
    for m in MODELS:
        if m not in data:
            print(f"WARN: no data for {m}")
            continue
        per_seed_means = []
        all_pooled = []
        per_seed_n_folds: dict[int, int] = {}
        for seed, folds in data[m].items():
            if not folds:
                continue
            per_seed_means.append(statistics.mean(folds))
            all_pooled.extend(folds)
            per_seed_n_folds[seed] = len(folds)

        if not per_seed_means:
            continue

        row = {
            "model": m,
            "n_seeds": len(per_seed_means),
            "n_folds_per_seed": per_seed_n_folds,
            "across_seeds_mean": statistics.mean(per_seed_means),
            "across_seeds_std": (
                statistics.stdev(per_seed_means) if len(per_seed_means) > 1 else 0.0
            ),
            "pooled_mean": statistics.mean(all_pooled),
            "pooled_std": (
                statistics.stdev(all_pooled) if len(all_pooled) > 1 else 0.0
            ),
            "n_pooled": len(all_pooled),
            "per_seed_means": dict(zip(sorted(data[m].keys()), per_seed_means)),
        }
        summary.append(row)
    return summary


def write_csv(summary: list[dict]) -> None:
    out = Path("results/multiseed_summary.csv")
    with out.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(
            ["model", "n_seeds", "across_mean", "across_std",
             "pooled_mean", "pooled_std", "n_pooled"]
        )
        for r in summary:
            w.writerow([
                r["model"], r["n_seeds"],
                f'{r["across_seeds_mean"]:.4f}', f'{r["across_seeds_std"]:.4f}',
                f'{r["pooled_mean"]:.4f}', f'{r["pooled_std"]:.4f}',
                r["n_pooled"],
            ])
    print(f"Wrote {out}")


def print_markdown(summary: list[dict]) -> None:
    print()
    print("| Model | seeds | Across-seeds W-F1 | Pooled W-F1 (n=25) |")
    print("|---|---|---|---|")
    for r in summary:
        print(
            f'| `{r["model"]}` | {r["n_seeds"]} | '
            f'{r["across_seeds_mean"]:.4f} $\\pm$ {r["across_seeds_std"]:.4f} | '
            f'{r["pooled_mean"]:.4f} $\\pm$ {r["pooled_std"]:.4f} |'
        )
    print()
    print("Per-seed means (for spot-check):")
    for r in summary:
        per = ", ".join(
            f"{s}: {m:.4f}" for s, m in sorted(r["per_seed_means"].items())
        )
        print(f"  {r['model']}: {{{per}}}")


def main() -> int:
    data = load_per_seed_per_fold()
    summary = summarize(data)
    write_csv(summary)
    print_markdown(summary)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
