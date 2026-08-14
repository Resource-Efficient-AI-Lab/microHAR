"""PAMAP2 six-class (UCI HAR-equivalent) sweep (protocol v3, fixed-epoch).

Frontier anchors + both recurrent baselines + the no-PAA Transformer (to test
the PAA design observation) + the accuracy upper bound, 5 seeds each, matching
the paper's across-seed convention. Writes results/results_pamap2_6_seed{seed}.csv.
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
    "tinier_tf_paa_lite_f2",
    "tinier_tf_paa_lite_b2",
    "tinier_tf_paa_lite",
    "tinier_tf_paa_fat32",
    "tinier_tf_paa",
    "tinier_tf",
    "tinierhar",
    "microbi_convlstm",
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
        cfg["results"]["csv_file"] = f"results_pamap2_6_seed{seed}.csv"

        cfg_path = CFG_DIR / f"_pamap2_6_seed{seed}.yaml"
        cfg_path.write_text(yaml.safe_dump(cfg, sort_keys=False))
        print(f"\n##### PAMAP2-6 SEED {seed} #####", flush=True)

        for i, model in enumerate(MODELS, 1):

            import csv as _csv, os as _os
            _csvp = _os.path.join('results', f'results_pamap2_6_seed{seed}.csv')
            _n = 0
            if _os.path.isfile(_csvp):
                _n = sum(1 for _r in _csv.DictReader(open(_csvp)) if _r['model'] == model)
            if _n == 5:
                print(f'--- {model} seed={seed}: SKIP (already complete) ---', flush=True)
                continue
            t0 = time.time()
            print(f"\n--- [seed {seed}] [{i}/{len(MODELS)}] {model} ---", flush=True)
            result = subprocess.run(
                [str(PY), "run.py", "--config", str(cfg_path),
                 "--model", model, "--dataset", "pamap2_6"],
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
            )
            tail = "\n".join(result.stdout.splitlines()[-6:])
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
