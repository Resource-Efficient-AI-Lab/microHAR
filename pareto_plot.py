"""Regenerate the energy-accuracy Pareto frontier figure (paper Fig. 2).

Reads accuracy from results/multiseed_summary_v3.csv (across-seed mean/std,
protocol v3) and energy from the canonical on-device CSVs (current-monitor
method, schema-aware). Outputs vector PDF (used by LaTeX) + PNG preview.

Design: 3-class categorical palette validated for all-pairs CVD separation
(microHAR family / recurrent baselines / MLP-Mixer bound); every point
direct-labeled; neutral dashed step line for the frontier; thin gray error
bars (1 sd both axes); recessive grid.
"""
import csv
import statistics
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).parent

# key -> (display name, family, csv label fragment phone, csv label fragment watch)
MODELS = {
    "tinier_tf_paa_lite_f2": ("f2", "micro", "tinier_tf_paa_lite_f2", "paa_lite_f2"),
    "tinier_tf_paa_lite_b2": ("b2", "micro", "tinier_tf_paa_lite_b2", "paa_lite_b2"),
    "tinier_tf_paa_lite": ("lite", "micro", "tinier_tf_paa_lite (", "paa_lite ("),
    "tinier_tf_paa_fat32": ("wst", "micro", "tinier_tf_paa_fat32", "paa_fat32"),
    "tinier_tf_paa": ("paa", "micro", "tinier_tf_paa ", "paa ("),
    "tinier_tf": ("microHAR", "micro", "tinier_tf ", "tinier_tf ("),
    "tinierhar": ("TinierHAR", "rnn", "tinierhar", "tinierhar"),
    "microbi_convlstm": ("MicroBi", "rnn", "microbi_convlstm", "microbi_lstm"),
    "mlp_mixer": ("MLP-Mixer", "bound", "mlp_mixer", None),  # not deployable on watch
}

FAMILY = {
    "micro": dict(color="#2a78d6", label="microHAR family"),
    "rnn": dict(color="#eb6834", label="Recurrent baselines"),
    "bound": dict(color="#1baf7a", label="MLP-Mixer (accuracy bound)"),
}

TEXT_PRIMARY = "#0b0b0b"
TEXT_SECONDARY = "#52514e"
GRID = "#e3e2df"
ERRBAR = "#c2c1bd"
FRONTIER = "#9b9a96"


def load_accuracy():
    acc = {}
    with open(ROOT / "results" / "multiseed_summary_v3.csv") as f:
        for r in csv.DictReader(f):
            acc[r["model"]] = (float(r["across_mean"]), float(r["across_std"]))
    return acc


def load_energy(fname, frag):
    """Schema-aware parse: labels may embed commas; anchor numeric block from the right."""
    vals = []
    for cells in csv.reader(open(ROOT / "results" / "on_device" / fname, encoding="utf-8-sig")):
        if len(cells) >= 20 and frag in cells[4]:
            e_current, scale = float(cells[-2]), float(cells[-1])
            # May-2026 phone rows stored the current-method value unscaled
            vals.append(e_current * scale if e_current < 10 else e_current)
    return (statistics.mean(vals), statistics.stdev(vals)) if len(vals) > 1 else None


def frontier(points):
    """Non-dominated set (min energy, max accuracy), as a step path."""
    pts = sorted(points, key=lambda p: p[0])
    front, best = [], -1.0
    for e, a in pts:
        if a > best:
            front.append((e, a))
            best = a
    xs, ys = [], []
    for i, (e, a) in enumerate(front):
        if i:
            xs.append(e)
            ys.append(front[i - 1][1])
        xs.append(e)
        ys.append(a)
    return xs, ys


def panel(ax, device_csv, frag_idx, title, logx):
    acc = load_accuracy()
    pts_for_front = []
    for key, (name, fam, frag_p, frag_w) in MODELS.items():
        frag = (frag_p, frag_w)[frag_idx]
        if frag is None:
            continue
        en = load_energy(device_csv, frag)
        if en is None:
            continue
        (e_mean, e_std), (a_mean, a_std) = en, acc[key]
        c = FAMILY[fam]["color"]
        ax.errorbar(e_mean, a_mean, xerr=e_std, yerr=a_std, fmt="none",
                    ecolor=ERRBAR, elinewidth=1.1, capsize=2, capthick=1.1, zorder=2)
        ax.scatter([e_mean], [a_mean], s=52, color=c, edgecolors="white",
                   linewidths=1.4, zorder=4)
        # placement: "r" right, "l" left, "a" above, "b" below (per-name override)
        place = {"f2": "b", "paa": "l", "TinierHAR": "a", "MLP-Mixer": "l",
                 "wst": "a", "MicroBi": "r", "b2": "b", "microHAR": "r",
                 "lite": "r"}[name]
        if place == "r":
            xy, ha, va = ((e_mean * 1.06 if logx else e_mean + 28), a_mean), "left", "center"
        elif place == "l":
            xy, ha, va = ((e_mean / 1.06 if logx else e_mean - 28), a_mean), "right", "center"
        elif place == "a":
            xy, ha, va = (e_mean, a_mean + 0.0022), "center", "bottom"
        else:  # below
            xy, ha, va = (e_mean, a_mean - 0.0022), "center", "top"
        ax.annotate(name, xy, fontsize=7.2,
                    color=TEXT_SECONDARY, ha=ha, va=va, zorder=5)
        pts_for_front.append((e_mean, a_mean))

    fx, fy = frontier(pts_for_front)
    ax.plot(fx, fy, ls=(0, (4, 2)), lw=2.2, color="#6f6e6a", zorder=5)

    if logx:
        ax.set_xscale("log")
        ax.set_xticks([500, 1000, 2000, 4000])
        ax.set_xticklabels(["500", "1,000", "2,000", "4,000"])
        ax.xaxis.set_minor_formatter(plt.NullFormatter())
        ax.set_xlabel("Energy per inference (µJ, log scale)", fontsize=8.5)
    else:
        ax.set_xlabel("Energy per inference (µJ)", fontsize=8.5)
    ax.set_title(title, fontsize=9, color=TEXT_PRIMARY, pad=8)
    ax.set_ylim(0.913, 0.968)
    ax.grid(True, color=GRID, linewidth=0.7, zorder=0)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(TEXT_SECONDARY)
        ax.spines[s].set_linewidth(0.8)
    ax.tick_params(colors=TEXT_SECONDARY, labelsize=7.5)


def main():
    plt.rcParams["font.family"] = "DejaVu Sans"
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.6, 3.8))
    panel(ax1, "bench_results_galaxy_s9.csv", 0, "Phone", logx=True)
    panel(ax2, "bench_results_ticwatch_s2.csv", 1, "Smartwatch", logx=False)
    ax1.set_ylabel("Weighted F1 (across-seed mean)", fontsize=8.5)

    handles = [plt.Line2D([], [], marker="o", ls="", markersize=7, color=v["color"],
                          markeredgecolor="white", markeredgewidth=1.2, label=v["label"])
               for v in FAMILY.values()]
    handles.append(plt.Line2D([], [], ls=(0, (4, 3)), lw=1.6, color=FRONTIER,
                              label="Pareto frontier"))
    fig.legend(handles=handles, loc="lower center", ncol=4, frameon=False,
               fontsize=8, bbox_to_anchor=(0.5, -0.04))
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    fig.savefig(ROOT / "paper" / "pareto_energy_wf1.pdf", bbox_inches="tight")
    fig.savefig(ROOT / "paper" / "pareto_energy_wf1.png", dpi=200, bbox_inches="tight")
    print("wrote paper/pareto_energy_wf1.{pdf,png}")


if __name__ == "__main__":
    main()
