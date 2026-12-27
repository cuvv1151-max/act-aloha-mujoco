"""The figures of the report, from the committed tables.

    python -m report.plot           # docs/results.png and docs/curves.png
    python -m report.plot RUNS      # first gathers results/curves.csv from the logs in the archive's folder runs

results.png: how often every setting succeeds inside and outside the training square, and where standard ACT fails.
curves.png: the error during training, and the trial training that chose the number of steps.
"""
import csv
import json
import sys
from collections import Counter
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
ROWS = {"standard": "Standard ACT", "nocvae": "Without the CVAE", "standard25": "Looks again\nevery 25 steps",
        "nearest": "Copies the nearest\ndemonstration", "chunk10": "10 steps at a time"}
BLUE, GREY, ORANGE, RED, INK = "#1F5FBF", "#6B6B6B", "#B86E00", "#B3261E", "#222222"
STYLE = {"font.family": "DejaVu Sans", "font.size": 11, "axes.titlesize": 11, "axes.titlelocation": "left", "axes.labelsize": 11,
         "xtick.labelsize": 9, "ytick.labelsize": 9, "legend.fontsize": 10, "legend.frameon": False, "axes.edgecolor": INK,
         "axes.spines.top": False, "axes.spines.right": False}


def rates(ax, table, title):
    """Filled: success as in ACT's code. Open: the cube still held at the end. Bars: 95 % interval. Ticks: single seeds."""
    for y, name in enumerate(ROWS):
        colour = BLUE if name == "standard" else GREY
        for shift, d, fill in ((-.17, table[name], colour), (.17, table[name]["held_at_the_end"], "white")):
            ax.plot(d["interval"], [y+shift]*2, color=colour, lw=2, solid_capstyle="butt", zorder=2)
            if len(d["seeds"]) > 1:
                ax.plot(d["seeds"], [y+shift]*len(d["seeds"]), "|", color=colour, ms=8, mew=1.2, zorder=2)
            ax.plot(d["percent"], y+shift, "o", ms=6.5, mfc=fill, mec=colour, mew=1.5, zorder=3)
    ax.set(xlim=(0, 104), ylim=(len(ROWS)-.45, -.55), xticks=range(0, 101, 20), yticks=range(len(ROWS)), yticklabels=ROWS.values())
    ax.set_title(title)
    ax.tick_params(axis="y", length=0, labelsize=11, labelcolor=INK)
    ax.grid(axis="x", color="#E3E3E3", lw=.8)
    ax.set_axisbelow(True)


def places(ax, trials, demos):
    """Every tested position, marked by how many of the three standard policies succeed there."""
    won, at = Counter(), {}
    for r in trials:
        if r["policy"].startswith("standard-"):
            key = r["part"], r["position"]
            at[key], won[key] = (100*float(r["x"]), 100*float(r["y"])), won[key]+(r["best_stage"] == "4")
    xy, n = np.array(list(at.values())), np.array([won[k] for k in at])
    for some, style, label in ((n == 3, dict(marker="o", s=7, color="#A9BBD6"), "all three seeds succeed"),
                               ((n == 1) | (n == 2), dict(marker="^", s=20, color=ORANGE), "one or two succeed"),
                               (n == 0, dict(marker="x", s=20, color=RED, lw=1.2), "none succeeds")):
        ax.scatter(*xy[some].T, label=label, zorder=2, **style)
    ax.scatter(*(100*np.array(demos)).T, marker="+", s=42, color=INK, lw=1.3, label="demonstration", zorder=3)
    ax.plot([0, 20, 20, 0, 0], [40, 40, 60, 60, 40], color=INK, lw=1, zorder=1)
    ax.set(aspect="equal", xlim=(-4.8, 24.8), ylim=(35.2, 64.8), xticks=range(-5, 26, 5)[1:-1], yticks=range(40, 61, 5),
           xlabel="Cube, x (cm)", ylabel="Cube, y (cm)")


def draw(results, trials, positions):
    with plt.rc_context(STYLE):
        fig = plt.figure(figsize=(9.6, 5.5), layout="constrained")
        left, right = fig.subfigures(1, 2, width_ratios=(1.1, 1))
        above, below = left.subplots(2, 1, sharex=True)
        rates(above, results["test"], "Inside the training square (500 positions)")
        rates(below, results["outside"], "Up to 4 cm outside it (200 positions)")
        above.axvline(80, color=INK, lw=1, ls=(0, (4, 3)), zorder=1)
        above.text(81.5, len(ROWS)-1, "standard ACT\nhas to pass", va="center", fontsize=10, color=INK)
        below.set_xlabel("Successful trials (%)")
        handles = [plt.Line2D([], [], marker="o", ls="", ms=6.5, mfc=f, mec=GREY, mew=1.5, label=t) for f, t in
                   ((GREY, "success as in ACT's code"), ("white", "cube still held at the end"))]
        handles.append(plt.Line2D([], [], marker="|", ls="", ms=8, mew=1.2, color=GREY, label="a single seed"))
        below.legend(handles=handles, loc="lower right", handletextpad=.3)
        ax = right.subplots()
        places(ax, trials, positions["train"])
        ax.set_title("Where standard ACT succeeds")
        ax.legend(loc="upper center", bbox_to_anchor=(.5, -.12), ncols=2, handletextpad=.3, columnspacing=1.2)
    return fig


def curves(rows, steps):
    """rows: of curves.csv. steps: {success, held_at_the_end} of the trial training by the number of steps."""
    with plt.rc_context({**STYLE, "xtick.labelsize": 9}):
        fig, (*parts, last) = plt.subplots(1, 4, figsize=(9.6, 2.9), layout="constrained", width_ratios=(1, 1, 1, 1.15))
        for ax, name in zip(parts, ("standard", "nocvae", "chunk10")):
            for column, style, label in (("l1", dict(color=GREY, lw=1.2, ls=(0, (4, 2))), "training"), ("val_l1", dict(color=BLUE, lw=1.8), "validation")):
                found = {}
                for r in rows:
                    if r["run"].startswith(name+"-"):
                        found.setdefault(int(r["step"])/1000, []).append(float(r[column]))
                ax.plot(list(found), [np.mean(v) for v in found.values()], label=label, **style)
            ax.set(yscale="log", ylim=(.015, .2), xlim=(0, 41), xticks=(0, 20, 40), yticks=(.02, .05, .1, .2), xlabel="Thousand steps")
            ax.set_yticks([], minor=True)
            ax.set_yticklabels(("0.02", "0.05", "0.1", "0.2") if ax is parts[0] else [])
            ax.set_title(ROWS[name])
        parts[0].set_ylabel("Mean error (std. dev.)")
        parts[0].legend(loc="upper right", handlelength=1.6)
        for key, fill, label in (("success", BLUE, "success"), ("held_at_the_end", "white", "held at the end")):
            xs = [int(k)/1000 for k in steps[key]]
            last.plot(xs, list(steps[key].values()), "o-", color=BLUE, mfc=fill, mec=BLUE, mew=1.5, ms=6, lw=1.2, label=label)
        last.set(ylim=(-4, 106), xlim=(0, 84), xticks=(10, 20, 40, 80), yticks=(0, 25, 50, 75, 100), xlabel="Thousand steps", ylabel="Successful trials (%)")
        last.set_title("Trial on 100 dev positions")
        last.legend(loc="lower right")
    return fig


def gather(runs):
    """Every thousandth step of every run, the ones at which the validation error was measured."""
    with (ROOT/"results"/"curves.csv").open("w", newline="") as out:
        table = csv.writer(out, lineterminator="\n")
        table.writerow(["run", "step", "l1", "val_l1"])
        for log in sorted(Path(runs).glob("*/log.csv")):
            with log.open(newline="") as f:
                table.writerows([log.parent.name, r["step"], r["l1"], r["val_l1"]] for r in csv.DictReader(f) if r["val_l1"])


def main(folder=ROOT/"docs"):
    def read(name):
        text = (ROOT/"results"/name).read_text(encoding="utf-8")
        return json.loads(text) if name.endswith(".json") else list(csv.DictReader(text.splitlines()))
    figures = {"results.png": draw(read("results.json"), read("trials.csv"), read("positions.json")), "curves.png": curves(read("curves.csv"), read("steps.json"))}
    for name, fig in figures.items():
        fig.savefig(Path(folder)/name, dpi=170)
    return figures


if __name__ == "__main__":
    if sys.argv[1:]:
        gather(sys.argv[1])
    main()
