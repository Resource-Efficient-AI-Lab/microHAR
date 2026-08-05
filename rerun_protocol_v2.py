"""Protocol-v2 reruns: leak-free early stopping (inner validation split).

Reruns ALL 12 table-relevant models x 5 seeds under the corrected protocol
(train_model now monitors an inner subject-grouped validation split; the test
fold is scored once, at the end). Seed 42 is included: the old seed-42 rows in
results.csv were produced under the leaky protocol and are superseded.

Each seed writes to results/results_v2_seed{seed}.csv (fresh files; the
historical results.csv / results_seed*.csv are left untouched for audit).

Model order puts the champion-deciding ablation tail first so the
pre-registered champion rule (REVISION_PLAN.md §4b) gets evidence earliest.
"""

import subprocess
import sys
import time
from pathlib import Path

import yaml

PY = Path(".venv/Scripts/python.exe").resolve()
BASE_CFG = Path("configs/default.yaml")
CFG_DIR = Path("configs")

MODELS = [
    # Champion-deciding ablation tail (never multi-seeded before)
    "tinier_tf_paa_lite_b2f2",   # 3.4K / 34K MACs — the contested row
    "tinier_tf_paa_lite_b3f2",   # 3.4K / 40K MACs
    "tinier_tf_paa_lite_min",    # 3.4K / 30K MACs
    # The nine headline models
    "tinier_tf_paa_lite_f2",     # 3.5K claimed champion
    "tinier_tf_paa_lite_b2",     # 4.2K
    "tinier_tf_paa_lite",        # 4.5K
    "tinier_tf_paa",             # 9.5K
    "tinierhar",                 # 9.6K
    "tinier_tf",                 # 9.8K
    "microbi_convlstm",          # 10.5K
    "tinier_tf_paa_fat32",       # 12.4K (wst)
    "mlp_mixer",                 # 421K upper bound (slowest — last)
]

SEEDS = [42, 123, 456, 789, 2024]


def main() -> int:
    base_cfg = yaml.safe_load(BASE_CFG.read_text())
    started = time.time()
    fail_count = 0

    for seed in SEEDS:
        cfg = dict(base_cfg)
        cfg["seed"] = seed
        cfg["results"] = dict(cfg.get("results", {}))
        cfg["results"]["csv_file"] = f"results_v2_seed{seed}.csv"

        cfg_path = CFG_DIR / f"_v2_seed{seed}.yaml"
        cfg_path.write_text(yaml.safe_dump(cfg, sort_keys=False))
        print(f"\n##### PROTOCOL-V2 SEED {seed} ##### config: {cfg_path}", flush=True)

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
            tail = "\n".join(result.stdout.splitlines()[-12:])
            print(tail, flush=True)
            status = "OK" if result.returncode == 0 else f"FAIL rc={result.returncode}"
            if result.returncode != 0:
                fail_count += 1
            print(f"--- {model} seed={seed}: {status} ({time.time()-t0:.0f}s) ---",
                  flush=True)

    print(f"\nDONE in {(time.time()-started)/3600:.2f} h, failures: {fail_count}",
          flush=True)
    return 1 if fail_count else 0


if __name__ == "__main__":
    sys.exit(main())
