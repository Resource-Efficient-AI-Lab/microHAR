"""Multi-seed re-runs for IMWUT variance characterization.

Runs the top 8 paper_v3 models with seeds [123, 456, 789, 2024]
(seed=42 already done in results.csv). Each seed writes to its own CSV
under results/ to avoid clobbering the existing data.

After completion, aggregate.py-style summary is printed and a combined
file results/multiseed_combined.csv is written for downstream paper updates.
"""

import subprocess
import sys
import time
from pathlib import Path

import yaml

PY = Path(".venv/Scripts/python.exe").resolve()
BASE_CFG = Path("configs/default.yaml")
CFG_DIR = Path("configs")
RES_DIR = Path("results")

MODELS = [
    "tinier_tf_paa_lite_f2",    # 3.5K headline
    "tinier_tf_paa_lite",       # 4.5K sub-5K ablation baseline
    "tinier_tf_paa_lite_b2",    # 4.2K alternative sub-5K
    "tinier_tf_paa",            # 9.5K PAA reference
    "tinierhar",                # 9.6K TinierHAR baseline
    "tinier_tf",                # 9.8K no-PAA / former accuracy champion
    "microbi_convlstm",         # 10.5K efficiency reference
    "tinier_tf_paa_fat32",      # 12.4K new MAC-accuracy champion
    "mlp_mixer",                # 421K upper bound
]

SEEDS = [123, 456, 789, 2024]  # seed=42 already in results.csv


def main() -> int:
    base_cfg = yaml.safe_load(BASE_CFG.read_text())
    started = time.time()
    fail_count = 0

    for seed in SEEDS:
        cfg = dict(base_cfg)
        cfg["seed"] = seed
        cfg["results"] = dict(cfg.get("results", {}))
        cfg["results"]["csv_file"] = f"results_seed{seed}.csv"

        cfg_path = CFG_DIR / f"_seed{seed}.yaml"
        cfg_path.write_text(yaml.safe_dump(cfg, sort_keys=False))
        print(f"\n##### SEED {seed} ##### config: {cfg_path}", flush=True)

        for i, model in enumerate(MODELS, 1):
            t0 = time.time()
            print(f"\n--- [seed {seed}] [{i}/{len(MODELS)}] {model} ---", flush=True)
            result = subprocess.run(
                [str(PY), "run.py", "--config", str(cfg_path),
                 "--model", model, "--dataset", "uci_har"],
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
            )
            # Persist per-run log for debugging
            log_path = RES_DIR / "rerun_logs" / f"{model}_seed{seed}.log"
            log_path.parent.mkdir(parents=True, exist_ok=True)
            log_path.write_text(result.stdout)

            elapsed = time.time() - t0
            ok = result.returncode == 0
            tag = "OK" if ok else f"FAIL exit={result.returncode}"
            print(f"[{tag}] {model} seed={seed}  {elapsed:.0f}s", flush=True)
            if not ok:
                fail_count += 1

    total = time.time() - started
    print(f"\n##### DONE in {total/60:.1f} min, {fail_count} failures #####", flush=True)
    print("Per-seed CSVs:")
    for seed in SEEDS:
        p = RES_DIR / f"results_seed{seed}.csv"
        print(f"  {p}  (exists={p.exists()})")
    return 0 if fail_count == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
