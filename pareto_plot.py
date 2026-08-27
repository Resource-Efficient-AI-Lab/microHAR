"""Regenerate the energy-accuracy Pareto frontier figure (paper Fig. 2).

Reads results/on_device_fair/canonical_frontier_data.csv — a transcription of
the paper-canonical values (Table 8 energy, across-seed accuracy summaries) —
so the figure matches the tables by construction. The raw on-device CSVs mix
measurement generations and must NOT be re-aggregated naively (see 2026-08-21
provenance note in the session log).

Layout: phone panel with a broken x-axis (linear segment for the sub-1mJ
frontier cluster, log segment for the expensive baselines), watch panel linear
below. CVD-safe palette, direct labels, neutral dashed step frontier.
"""
import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).parent

FAMILY = {
    "micro": dict(color="#2a78d6", label="microHAR family"),
    "compact": dict(color="#eb6834", label="Compact recurrent baselines"),
    "bound": dict(color="#1baf7a", label="MLP-Mixer (accuracy bound)"),
    "other": dict(color="#8a8986", label="Additional baselines (phone only)"),
}

TEXT_PRIMARY = "#0b0b0b"
TEXT_SECONDARY = "#52514e"
GRID = "#e3e2df"
ERRBAR = "#c2c1bd"
FRONTIER = "#6f6e6a"

BREAK = 950  # phone axis split (µJ)


def load_data():
    with open(ROOT / "results" / "on_device_fair" / "canonical_frontier_data.csv") as f:
        return list(csv.DictReader(f))


def frontier(points):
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
    return xs, ys, front


def draw_points(ax, rows, device, offsets, label_size=9):
    pts = []
    for r in rows:
        e = r[f"{device}_e_mean"]
        if not e:
            continue
        e_mean, e_std = float(e), float(r[f"{device}_e_std"])
        a_mean = float(r["wf1_mean"])
        a_std = float(r["wf1_std"]) if r["wf1_std"] else None
        c = FAMILY[r["family"]]["color"]
        ax.errorbar(e_mean, a_mean, xerr=e_std,
                    yerr=a_std if a_std else None, fmt="none", ecolor=ERRBAR,
                    elinewidth=1.1, capsize=2, capthick=1.1, zorder=2)
        ax.scatter([e_mean], [a_mean], s=64, color=c, edgecolors="white",
                   linewidths=1.5, zorder=4)
        if r["display"] in offsets:
            dx, dy, ha = offsets[r["display"]]
            x = e_mean * dx if ax.get_xscale() == "log" else e_mean + dx
            ax.annotate(r["display"], (x, a_mean + dy), fontsize=label_size,
                        color=TEXT_SECONDARY, ha=ha, va="center", zorder=5)
        pts.append((e_mean, a_mean))
    return pts


def style(ax, xlabel=None, ylabel=None, left_spine=True):
    ax.grid(True, color=GRID, linewidth=0.7, zorder=0)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.spines["bottom"].set_color(TEXT_SECONDARY)
    ax.spines["bottom"].set_linewidth(0.8)
    if left_spine:
        ax.spines["left"].set_color(TEXT_SECONDARY)
        ax.spines["left"].set_linewidth(0.8)
    else:
        ax.spines["left"].set_visible(False)
        ax.tick_params(left=False, labelleft=False)
    ax.tick_params(colors=TEXT_SECONDARY, labelsize=9)
    if xlabel:
        ax.set_xlabel(xlabel, fontsize=10)
    if ylabel:
        ax.set_ylabel(ylabel, fontsize=10)


def break_marks(ax_l, ax_r):
    kw = dict(marker=[(-1, -2), (1, 2)], markersize=10, linestyle="none",
              color=TEXT_SECONDARY, mec=TEXT_SECONDARY, mew=1, clip_on=False)
    ax_l.plot([1], [0], transform=ax_l.transAxes, **kw)
    ax_r.plot([0], [0], transform=ax_r.transAxes, **kw)


def main():
    plt.rcParams["font.family"] = "DejaVu Sans"
    rows = load_data()

    fig = plt.figure(figsize=(9.6, 7.4))
    gs = fig.add_gridspec(2, 2, width_ratios=[3, 2], height_ratios=[1, 1],
                          hspace=0.52, wspace=0.045)
    axl = fig.add_subplot(gs[0, 0])
    axr = fig.add_subplot(gs[0, 1], sharey=axl)
    ax2 = fig.add_subplot(gs[1, :])

    # ---- Phone, left segment: linear, the frontier cluster ----
    cluster_rows = [r for r in rows if r["phone_e_mean"]
                    and float(r["phone_e_mean"]) < BREAK]
    left_offsets = {
        "f2": (0, -0.0060, "center"),
        "b2": (10, -0.0055, "center"),
        "lite": (12, -0.0035, "left"),
        "wst": (-12, 0.0035, "right"),
        "paa": (12, -0.0030, "left"),
        "microHAR": (0, 0.0060, "center"),
        "TinierHAR": (0, 0.0060, "center"),
        "MicroBi": (12, 0, "left"),
    }
    lpts = draw_points(axl, cluster_rows, "phone", left_offsets)
    fx, fy, front = frontier(lpts)
    axl.plot(fx, fy, ls=(0, (4, 2)), lw=2.0, color=FRONTIER, zorder=3)
    # frontier continues toward the right segment at the last frontier level
    top = front[-1][1]
    axl.plot([front[-1][0], BREAK], [top, top], ls=(0, (4, 2)), lw=2.0,
             color=FRONTIER, zorder=3)
    axl.set_xlim(400, BREAK)
    axl.set_ylim(0.885, 0.972)
    style(axl, ylabel="Weighted F-1 (across-seed mean)")

    # ---- Phone, right segment: log, the expensive baselines ----
    exp_rows = [r for r in rows if r["phone_e_mean"]
                and float(r["phone_e_mean"]) >= BREAK]
    right_offsets = {
        "MLP-Mixer": (1.09, 0, "left"),
        "TinyHAR": (1.09, 0, "left"),
        "MobileNet 1D": (1.09, 0, "left"),
        "XTinyHAR": (1.09, 0, "left"),
        "TCN": (1.09, 0, "left"),
        "DeepConvLSTM": (0.91, 0.0028, "right"),
    }
    axr.set_xscale("log")
    draw_points(axr, exp_rows, "phone", right_offsets)
    # frontier: flat at `top` until the mixer, then step up
    mixer = next(r for r in rows if r["display"] == "MLP-Mixer")
    mx, ma = float(mixer["phone_e_mean"]), float(mixer["wf1_mean"])
    axr.plot([BREAK, mx, mx], [top, top, ma], ls=(0, (4, 2)), lw=2.0,
             color=FRONTIER, zorder=3)
    axr.set_xlim(BREAK, 60000)
    axr.set_xticks([1000, 2000, 5000, 10000, 40000])
    axr.set_xticklabels(["1,000", "2,000", "5,000", "10,000", "40,000"])
    axr.xaxis.set_minor_formatter(plt.NullFormatter())
    style(axr, left_spine=False)
    break_marks(axl, axr)
    fig.text(0.5, 0.965, "Phone", fontsize=11, color=TEXT_PRIMARY,
             ha="center")
    fig.text(0.5, 0.535, "Energy per inference (µJ; linear below 950, log above)",
             fontsize=10, color=TEXT_PRIMARY, ha="center")

    # ---- Watch panel ----
    watch_offsets = {
        "f2": (0, -0.0040, "center"),
        "b2": (0, 0.0038, "center"),
        "lite": (18, -0.0015, "left"),
        "wst": (-18, 0, "right"),
        "paa": (12, 0.0025, "left"),
        "microHAR": (18, 0, "left"),
        "TinierHAR": (0, 0.0038, "center"),
        "MicroBi": (18, 0, "left"),
    }
    wpts = draw_points(ax2, rows, "watch", watch_offsets)
    wfx, wfy, _ = frontier(wpts)
    ax2.plot(wfx, wfy, ls=(0, (4, 2)), lw=2.0, color=FRONTIER, zorder=3)
    ax2.set_ylim(0.915, 0.968)
    ax2.set_title("Smartwatch", fontsize=11, color=TEXT_PRIMARY, pad=8)
    style(ax2, xlabel="Energy per inference (µJ)",
          ylabel="Weighted F-1 (across-seed mean)")

    handles = [plt.Line2D([], [], marker="o", ls="", markersize=8,
                          color=v["color"], markeredgecolor="white",
                          markeredgewidth=1.2, label=v["label"])
               for v in FAMILY.values()]
    handles.append(plt.Line2D([], [], ls=(0, (4, 3)), lw=1.8, color=FRONTIER,
                              label="Pareto frontier"))
    fig.legend(handles=handles, loc="lower center", ncol=3, frameon=False,
               fontsize=9.5, bbox_to_anchor=(0.5, -0.01))
    fig.subplots_adjust(top=0.93, bottom=0.13, left=0.085, right=0.97)
    fig.savefig(ROOT / "paper" / "pareto_energy_wf1.pdf", bbox_inches="tight")
    fig.savefig(ROOT / "paper" / "pareto_energy_wf1.png", dpi=200,
                bbox_inches="tight")
    print("wrote paper/pareto_energy_wf1.{pdf,png}")


if __name__ == "__main__":
    main()
