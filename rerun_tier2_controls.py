"""Round-7 review controls (protocol v3, fixed-epoch).

Part A - shrunk-baseline controls: TinierHAR and MicroBi-ConvLSTM scaled into
the sub-5K band (tinierhar_4k 4.8K, microbi_convlstm_4k 4.0K), 5 seeds on
UCI HAR, matching the paper's across-seed convention. Tests whether the sub-5K
frontier segment survives baselines that are allowed to compete there.
Writes results/results_shrunk4k_seed{seed}.csv.

Part B - tuned-mixer PAMAP2 control: MLP-Mixer on 18-class PAMAP2 under three
recipe perturbations (lower lr, higher lr, doubled epochs), 2 seeds each.
Tests whether the mixer's PAMAP2 collapse is an artifact of the shared
TinierHAR-tuned recipe. Writes results/results_mixer_ctrl_{tag}_seed{seed}.csv.
"""

import subprocess
import sys
import time
from pathlib import Path

import yaml

PY = Path(".venv/Scripts/python.exe").resolve()
BASE_CFG = Path("configs/default.yaml")
CFG_DIR = Path("configs")

SEEDS = [42, 123, 456, 789, 2024]

MIXER_VARIANTS = [
    # tag, overrides vs the frozen recipe (lr 1e-3, 100 epochs)
    ("lr3e4", {"lr": 0.0003}),
    ("lr3e3", {"lr": 0.003}),
    ("ep200", {"max_epochs": 200}),
]
MIXER_SEEDS = [42, 123]


def run_one(cfg_path, model, dataset):
    t0 = time.time()
    result = subprocess.run(
        [str(PY), "run.py", "--config", str(cfg_path),
         "--model", model, "--dataset", dataset],
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )
    tail = "\n".join(result.stdout.splitlines()[-6:])
    print(tail, flush=True)
    status = "OK" if result.returncode == 0 else f"FAIL rc={result.returncode}"
    print(f"--- {model}: {status} ({time.time()-t0:.0f}s) ---", flush=True)
    return result.returncode == 0


def make_cfg(base, seed, csv_file, extra_training=None):
    cfg = dict(base)
    cfg["seed"] = seed
    cfg["training"] = dict(cfg.get("training", {}))
    cfg["training"]["early_stopping_patience"] = 0
    cfg["training"]["val_split"] = False
    if extra_training:
        cfg["training"].update(extra_training)
    cfg["results"] = dict(cfg.get("results", {}))
    cfg["results"]["csv_file"] = csv_file
    return cfg


def main() -> int:
    base = yaml.safe_load(BASE_CFG.read_text())
    started = time.time()
    failures = 0

    print("##### PART A: shrunk-baseline controls (UCI HAR) #####", flush=True)
    for seed in SEEDS:
        cfg = make_cfg(base, seed, f"results_shrunk4k_seed{seed}.csv")
        cfg_path = CFG_DIR / f"_shrunk4k_seed{seed}.yaml"
        cfg_path.write_text(yaml.safe_dump(cfg, sort_keys=False))
        for model in ["tinierhar_4k", "microbi_convlstm_4k"]:
            print(f"\n--- [seed {seed}] {model} ---", flush=True)
            if not run_one(cfg_path, model, "uci_har"):
                failures += 1

    print("\n##### PART B: tuned-mixer PAMAP2 controls #####", flush=True)
    for tag, overrides in MIXER_VARIANTS:
        for seed in MIXER_SEEDS:
            cfg = make_cfg(base, seed,
                           f"results_mixer_ctrl_{tag}_seed{seed}.csv",
                           extra_training=overrides)
            cfg_path = CFG_DIR / f"_mixer_ctrl_{tag}_seed{seed}.yaml"
            cfg_path.write_text(yaml.safe_dump(cfg, sort_keys=False))
            print(f"\n--- [mixer {tag}] [seed {seed}] ---", flush=True)
            if not run_one(cfg_path, "mlp_mixer", "pamap2"):
                failures += 1

    print(f"\nDONE in {(time.time()-started)/3600:.2f} h, failures: {failures}",
          flush=True)
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
