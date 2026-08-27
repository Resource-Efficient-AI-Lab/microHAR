"""Regenerate the energy-accuracy Pareto frontier figure (paper Fig. 2).

Reads results/on_device_fair/canonical_frontier_data.csv — a transcription of
the paper-canonical values (Table 8 energy, across-seed accuracy summaries) —
so the figure matches the tables by construction. The raw on-device CSVs mix
measurement generations and must NOT be re-aggregated naively (see 2026-08-21
provenance note in the session log).

Style: bubble chart (area ~ parameter count), dot legend on top, dotted
reference lines with boxed labels (0.95 deployment threshold, MLP-Mixer
accuracy bound), no grid, direct labels. Phone panel keeps a broken x-axis
(linear cluster segment + log tail); watch panel linear. Standard deviations
live in Table 8; the figure shows means only.
"""
import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).parent

FAMILY = {
    "micro": dict(color="#2a78d6", label="microHAR family"),
    "compact": dict(color="#eb6834", label="compact recurrent baselines"),
    "bound": dict(color="#1baf7a", label="MLP-Mixer"),
    "other": dict(color="#b56bb0", label="other baselines (phone only)"),
}

TEXT_PRIMARY = "#1a1a1a"
TEXT_SECONDARY = "#4a4a48"
REFLINE = "#9b9a96"
FRONTIER = "#77766f"

BREAK = 950  # phone axis split (µJ)
BOUND = 0.9588  # MLP-Mixer accuracy bound
THRESH = 0.95  # deployment threshold used for the b2 claim


def load_data():
    with open(ROOT / "results" / "on_device_fair" / "canonical_frontier_data.csv") as f:
        return list(csv.DictReader(f))


def bubble(params_k):
    return 30 + 1.05 * float(params_k)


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


def draw_points(ax, rows, device, offsets, label_size=8.5):
    pts = []
    for r in rows:
        e = r[f"{device}_e_mean"]
        if not e:
            continue
        e_mean, a_mean = float(e), float(r["wf1_mean"])
        c = FAMILY[r["family"]]["color"]
        ax.scatter([e_mean], [a_mean], s=bubble(r["params_k"]), color=c,
                   edgecolors="white", linewidths=1.0, zorder=4, alpha=0.92)
        if r["display"] in offsets:
            dx, dy, ha = offsets[r["display"]]
            x = e_mean * dx if ax.get_xscale() == "log" else e_mean + dx
            ax.annotate(r["display"], (x, a_mean + dy), fontsize=label_size,
                        color=TEXT_PRIMARY, ha=ha, va="center", zorder=6)
        pts.append((e_mean, a_mean))
    return pts


def refline(ax, y, text=None, x=0.012, ha="left"):
    ax.axhline(y, ls=(0, (1.5, 2.5)), lw=1.0, color=REFLINE, zorder=1)
    if text:
        ax.text(x, y, text, transform=ax.get_yaxis_transform(),
                fontsize=7.5, color=TEXT_SECONDARY, va="center", ha=ha,
                zorder=6,
                bbox=dict(boxstyle="round,pad=0.32", fc="white",
                          ec="#d8d7d3", lw=0.8))


def style(ax, xlabel=None, ylabel=None, left_spine=True):
    ax.grid(False)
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
        ax.set_xlabel(xlabel, fontsize=10, color=TEXT_PRIMARY)
    if ylabel:
        ax.set_ylabel(ylabel, fontsize=10, color=TEXT_PRIMARY)


def break_marks(ax_l, ax_r):
    kw = dict(marker=[(-1, -2), (1, 2)], markersize=10, linestyle="none",
              color=TEXT_SECONDARY, mec=TEXT_SECONDARY, mew=1, clip_on=False)
    ax_l.plot([1], [0], transform=ax_l.transAxes, **kw)
    ax_r.plot([0], [0], transform=ax_r.transAxes, **kw)


def main():
    plt.rcParams["font.family"] = "DejaVu Sans"
    rows = load_data()

    fig = plt.figure(figsize=(9.8, 7.6))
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
        "b2": (8, -0.0058, "center"),
        "lite": (11, -0.0038, "left"),
        "wst": (-11, 0.0040, "right"),
        "paa": (11, -0.0034, "left"),
        "microHAR": (0, 0.0062, "center"),
        "TinierHAR": (0, 0.0062, "center"),
        "MicroBi": (12, 0, "left"),
    }
    lpts = draw_points(axl, cluster_rows, "phone", left_offsets)
    fx, fy, front = frontier(lpts)
    axl.plot(fx, fy, ls=(0, (4, 2)), lw=1.6, color=FRONTIER, zorder=3)
    top = front[-1][1]
    axl.plot([front[-1][0], BREAK], [top, top], ls=(0, (4, 2)), lw=1.6,
             color=FRONTIER, zorder=3)
    refline(axl, THRESH)
    refline(axl, BOUND)
    axl.set_xlim(400, BREAK)
    axl.set_ylim(0.885, 0.974)
    style(axl, ylabel="Weighted F-1 (across-seed mean)")

    # ---- Phone, right segment: log, the expensive baselines ----
    exp_rows = [r for r in rows if r["phone_e_mean"]
                and float(r["phone_e_mean"]) >= BREAK]
    right_offsets = {
        "MLP-Mixer": (1.35, 0, "left"),
        "TinyHAR": (1.11, 0, "left"),
        "MobileNet 1D": (1.11, 0, "left"),
        "XTinyHAR": (1.11, 0, "left"),
        "TCN": (1.11, 0, "left"),
        "DeepConvLSTM": (0.89, 0.0030, "right"),
    }
    axr.set_xscale("log")
    draw_points(axr, exp_rows, "phone", right_offsets)
    mixer = next(r for r in rows if r["display"] == "MLP-Mixer")
    mx, ma = float(mixer["phone_e_mean"]), float(mixer["wf1_mean"])
    axr.plot([BREAK, mx, mx], [top, top, ma], ls=(0, (4, 2)), lw=1.6,
             color=FRONTIER, zorder=3)
    refline(axr, THRESH, "0.95 = deployment threshold", x=0.985, ha="right")
    refline(axr, BOUND)
    axr.text(0.03, BOUND + 0.0034, "0.959 = accuracy bound (MLP-Mixer, 421.7K)",
             transform=axr.get_yaxis_transform(), fontsize=7.5,
             color=TEXT_SECONDARY, va="bottom", ha="left", zorder=6,
             bbox=dict(boxstyle="round,pad=0.32", fc="white", ec="#d8d7d3",
                       lw=0.8))
    axr.set_xlim(BREAK, 70000)
    axr.set_xticks([1000, 2000, 5000, 10000, 40000])
    axr.set_xticklabels(["1,000", "2,000", "5,000", "10,000", "40,000"])
    axr.xaxis.set_minor_formatter(plt.NullFormatter())
    style(axr, left_spine=False)
    break_marks(axl, axr)
    fig.text(0.5, 0.940, "Phone", fontsize=11.5, color=TEXT_PRIMARY,
             ha="center", weight="bold")
    fig.text(0.5, 0.527, "Energy per inference (µJ; linear below 950, log above)",
             fontsize=10, color=TEXT_PRIMARY, ha="center")

    # ---- Watch panel ----
    watch_offsets = {
        "f2": (0, -0.0044, "center"),
        "b2": (0, 0.0042, "center"),
        "lite": (18, -0.0016, "left"),
        "wst": (-18, 0, "right"),
        "paa": (12, 0.0028, "left"),
        "microHAR": (18, 0, "left"),
        "TinierHAR": (0, 0.0042, "center"),
        "MicroBi": (18, 0, "left"),
    }
    wpts = draw_points(ax2, rows, "watch", watch_offsets)
    wfx, wfy, _ = frontier(wpts)
    ax2.plot(wfx, wfy, ls=(0, (4, 2)), lw=1.6, color=FRONTIER, zorder=3)
    refline(ax2, THRESH, "0.95 = deployment threshold", x=0.988, ha="right")
    ax2.set_ylim(0.915, 0.968)
    ax2.set_title("Smartwatch", fontsize=11.5, color=TEXT_PRIMARY, pad=8,
                  weight="bold")
    style(ax2, xlabel="Energy per inference (µJ)",
          ylabel="Weighted F-1 (across-seed mean)")

    # ---- top dot legend + bubble-size key ----
    handles = [plt.Line2D([], [], marker="o", ls="", markersize=7,
                          color=v["color"], markeredgecolor="white",
                          markeredgewidth=0.8, label=v["label"])
               for v in FAMILY.values()]
    handles.append(plt.Line2D([], [], ls=(0, (4, 3)), lw=1.6, color=FRONTIER,
                              label="Pareto frontier"))
    fig.legend(handles=handles, loc="upper center", ncol=5, frameon=False,
               fontsize=8.5, bbox_to_anchor=(0.5, 1.005),
               handletextpad=0.15, columnspacing=0.9)
    # bubble-size key: two reference bubbles in the phone-right dead space
    for pk, label, y in [(10, "10K params", 0.9065), (400, "400K params", 0.8955)]:
        axr.scatter([9500], [y], s=bubble(pk), color="#ffffff",
                    edgecolors=TEXT_SECONDARY, linewidths=0.9, zorder=5)
        axr.annotate(label, (12500, y), fontsize=7.5,
                     color=TEXT_SECONDARY, ha="left", va="center", zorder=6)

    fig.subplots_adjust(top=0.905, bottom=0.09, left=0.085, right=0.97)
    fig.savefig(ROOT / "paper" / "pareto_energy_wf1.pdf", bbox_inches="tight")
    fig.savefig(ROOT / "paper" / "pareto_energy_wf1.png", dpi=200,
                bbox_inches="tight")
    print("wrote paper/pareto_energy_wf1.{pdf,png}")


if __name__ == "__main__":
    main()
