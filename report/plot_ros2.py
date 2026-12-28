"""The figure of the ROS 2 report, from the committed tables:   python -m report.plot_ros2 [FILE]        # docs/ros2.png"""
import csv
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
BLUE, GREY, ORANGE, INK = "#1F5FBF", "#6B6B6B", "#B86E00", "#222222"
STYLE = {"font.family": "DejaVu Sans", "font.size": 11, "axes.titlesize": 11, "axes.titlelocation": "left", "axes.labelsize": 11, "xtick.labelsize": 9, "ytick.labelsize": 9,
         "legend.fontsize": 10, "legend.frameon": False, "axes.edgecolor": INK, "axes.spines.top": False, "axes.spines.right": False}
WAYS = {"wait": ("stands still while it thinks", GREY, dict(marker="s", ms=10, mfc="white", mew=1.6)), "ahead": ("thinks ahead, skips the steps already made", BLUE, dict(marker="o", ms=5.5)),
        "rewind": ("thinks ahead, starts every plan over", ORANGE, dict(marker="^", ms=7))}
STEPS = 0, 10, 25, 50


def draw(results, trials, looks):
    plt.rcParams.update(STYLE)
    fig, (a, b, c) = plt.subplots(1, 3, figsize=(10.4, 3.7), gridspec_kw=dict(wspace=.34, left=.065, right=.985, top=.88, bottom=.33))
    handed = {}
    for r in trials:
        if r["test"] == "fixed delay" and r["handed_over_s"]:
            handed.setdefault((r["way"], round(50*float(r["delay_s"]))), []).append(float(r["handed_over_s"]))
    for way, (label, colour, mark) in WAYS.items():
        rows = [results["late"]["none 0" if d == 0 else f"{way} {d}"]["success"] for d in STEPS]
        x, y = np.array(STEPS)/50, np.array([r["percent"] for r in rows])
        a.errorbar(x, y, np.abs(np.array([r["interval"] for r in rows]).T-y), color=colour, lw=1.8, elinewidth=1.4, capsize=2.5, label=label, zorder=3, **mark)
        b.plot(x, [np.median(handed["none", 0] if d == 0 else handed[way, d]) for d in STEPS], color=colour, lw=1.8, zorder=3, **mark)
    own = np.array([float(r["picture_to_action_ms"]) for r in looks if r["run"].startswith("ahead")])
    live, at = results["live"]["ahead"]["success"], np.median(own)/1000
    a.errorbar(at, live["percent"], [[live["percent"]-live["interval"][0]], [live["interval"][1]-live["percent"]]], color=INK, marker="*", ms=12, lw=0, elinewidth=1.4, capsize=2.5, mec="white",
               mew=.6, label="laptop in real time, thinks ahead", zorder=5)
    b.plot(at, np.median([float(r["handed_over_s"]) for r in trials if r["test"].startswith("real") and r["way"] == "ahead" and r["handed_over_s"]]), color=INK, marker="*", ms=12, lw=0, mec="white", mew=.6, zorder=5)
    a.set(ylim=(-3, 105), ylabel="Successful trials (%)", yticks=range(0, 101, 20))
    b.set(ylim=(4.5, 9.3), ylabel="Time until handed over (s)", yticks=range(5, 10))
    for ax in (a, b):
        ax.set(xlabel="Delay of every new plan (s)", xticks=(0, .2, .5, 1), xticklabels=("0", "0.2", "0.5", "1"), xlim=(-.06, 1.06))
    c.hist(own, bins=np.arange(80, 341, 20), color=BLUE, ec="white", lw=.8)
    c.axvline(500, color=INK, lw=1.4, ls="--")
    c.text(490, .97, "looks 0.5 s\nahead", ha="right", va="top", transform=c.get_xaxis_transform(), fontsize=10)
    c.annotate(f"longest\n{own.max():.0f} ms", (own.max(), 4), (own.max()+30, .3*c.get_ylim()[1]), ha="center", va="bottom", fontsize=10, arrowprops=dict(arrowstyle="-", color=INK, lw=.9, shrinkB=2))
    c.set(xlim=(0, 530), xlabel="From picture to new motion (ms)", ylabel="Looks in 300 trials", xticks=range(0, 501, 100))
    for ax, title in ((a, "Success"), (b, "Time for the task"), (c, "Delay on the laptop, in real time")):
        ax.set_title(title)
        ax.grid(axis="y", color="#E3E3E3", lw=.8)
        ax.set_axisbelow(True)
    fig.legend(*a.get_legend_handles_labels(), loc="lower center", ncols=2, columnspacing=2.4, handletextpad=.6)
    return fig


def table(path):
    with (ROOT/path).open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def main(file=ROOT/"docs"/"ros2.png"):
    fig = draw(json.loads((ROOT/"ros2"/"results"/"results.json").read_text(encoding="utf-8")), table("ros2/results/trials.csv"), table("ros2/results/looks.csv"))
    fig.savefig(file, dpi=170)
    plt.close(fig)


if __name__ == "__main__":
    main(*sys.argv[1:])
