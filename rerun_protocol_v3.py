"""Protocol-v3 reruns: fixed-epoch training (no selection, full training partition).

Same 12-model x 5-seed grid as rerun_protocol_v2.py, but with
early_stopping_patience: 0 and val_split: false — models train the full
pre-committed 100 epochs (cosine-restart trough) on the entire training
partition and the test fold is scored once at the end. Leak-free with no
training-data sacrifice; see REVISION_PLAN.md decomposition note.

Writes results/results_v3_seed{seed}.csv.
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
    "tinier_tf_paa_lite_b2f2",
    "tinier_tf_paa_lite_b3f2",
    "tinier_tf_paa_lite_min",
    "tinier_tf_paa_lite_f2",
    "tinier_tf_paa_lite_b2",
    "tinier_tf_paa_lite",
    "tinier_tf_paa",
    "tinierhar",
    "tinier_tf",
    "microbi_convlstm",
    "tinier_tf_paa_fat32",
    "mlp_mixer",
]

SEEDS = [42, 123, 456, 789, 2024]


def main() -> int:
    base_cfg = yaml.safe_load(BASE_CFG.read_text())
    started = time.time()
    fail_count = 0

    for seed in SEEDS:
        cfg = dict(base_cfg)
        cfg["seed"] = seed
        cfg["training"] = dict(cfg.get("training", {}))
        cfg["training"]["early_stopping_patience"] = 0
        cfg["training"]["val_split"] = False
        cfg["results"] = dict(cfg.get("results", {}))
        cfg["results"]["csv_file"] = f"results_v3_seed{seed}.csv"

        cfg_path = CFG_DIR / f"_v3_seed{seed}.yaml"
        cfg_path.write_text(yaml.safe_dump(cfg, sort_keys=False))
        print(f"\n##### PROTOCOL-V3 SEED {seed} ##### config: {cfg_path}", flush=True)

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
            tail = "\n".join(result.stdout.splitlines()[-8:])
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
