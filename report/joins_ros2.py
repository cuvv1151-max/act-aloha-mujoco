"""After the fact: what happens when a new plan takes over from the old one, and where the trials fail.

    python -m report.joins_ros2 ros2_results.zip [FILE]          # writes ros2/results/joins.json

jump: how far the target of the farthest arm joint moves in the one step at which the new plan takes over, in degrees.
dropped: failed trials that had lifted the cube; soon: they lose it for good within SOON steps after a take-over.
lost: trials that succeed, but the left hand no longer has the cube at the end; at_the_last_take_over: then, or later.
apart: at the last take-over the old plan has already opened the right hand and the new one still has it closed.
behind: how many steps later than the old plan the new one opens it in these trials: least, median, most.
"""
import csv
import io
import json
import sys
import zipfile
from pathlib import Path

import numpy as np

from report.aim import Hand

ROOT = Path(__file__).resolve().parent.parent
LEFT, RIGHT, RIGHT_HAND, SOON = slice(0, 6), slice(7, 13), 13, 10
CASES = [("none", 0)]+[(way, delay) for delay in (10, 25, 50) for way in ("wait", "ahead", "rewind")]


def jumps(actions, step):
    """Degrees, (left arm, right arm), of one trial."""
    moved = np.degrees(np.abs(actions[step].astype(float)-actions[step-1])*1e-4)
    return float(moved[LEFT].max()), float(moved[RIGHT].max())


def spread(values):
    return np.percentile(values, (0, 50, 100)).round(1).tolist() if len(values) else None


def trial(actions, stages, turns):
    """turns: the steps at which a new plan takes over."""
    step, hand = turns[-1], actions[:, RIGHT_HAND] > 5000
    left, right = jumps(actions, step)
    found = dict(jumps=[max(jumps(actions, t)) for t in turns], left=left, right=right, won=bool((stages == 4).any()), held=bool(stages[-1] == 4), best=int(stages.max()),
                 apart=bool(hand[step-1] and not hand[step]), behind=0, lost=0, soon=False)
    if found["apart"]:
        opened, again = step-int((~hand[:step])[::-1].argmax()), np.flatnonzero(hand[step:])        # opened: by the old plan
        found["behind"] = step+int(again[0])-opened if len(again) else 0
    if found["won"] and not found["held"]:
        found["lost"] = len(stages)-int((stages[::-1] == 4).argmax())
    if not found["won"] and found["best"] >= 2:
        last = len(stages)-int((stages[::-1] >= 2).argmax())
        found["soon"] = any(t <= last <= t+SOON for t in turns)
    return dict(found, there=found["lost"] >= step)


def summary(trials):
    every, failed = np.concatenate([t["jumps"] for t in trials]), [t for t in trials if not t["won"]]
    def of(some):
        apart = [t["behind"] for t in some if t["apart"]]
        return dict(trials=len(some), jump=spread([max(t["left"], t["right"]) for t in some]), in_the_left_arm=sum(t["left"] > t["right"] for t in some), apart=len(apart), behind=spread(apart))
    return dict(trials=len(trials), jump=dict(zip(("median", "p95", "max"), np.percentile(every, (50, 95, 100)).round(1).tolist()), n=len(every)),
                failed=dict(all=len(failed), never_touched=sum(t["best"] == 0 for t in failed), touched=sum(t["best"] == 1 for t in failed),
                            dropped=sum(t["best"] >= 2 for t in failed), soon=sum(t["soon"] for t in failed)),
                lost=sum(t["lost"] > 0 for t in trials), at_the_last_take_over=of([t for t in trials if t["there"]]), held=of([t for t in trials if t["held"]]))


def main(archive, file=ROOT/"ros2"/"results"/"joins.json"):
    z = zipfile.ZipFile(archive)
    names = sorted(n for n in z.namelist() if n.endswith(".npz"))

    def read(name):
        with np.load(io.BytesIO(z.read(name))) as f:
            return {k: f[k] for k in f.files}

    found, usual = {}, []
    for way, delay in CASES:
        trials = []
        for r in (read(n) for n in names if n.startswith("late/") and f"/{way}-{delay}-" in n):
            turns = [int(t)+delay for t in r["looks"][1:]]
            trials += [trial(a, s, turns) for a, s in zip(r["actions"], r["stages"])]
            if way == "none":
                usual += [max(jumps(a, k)) for a in r["actions"] for k in range(turns[0]+1, turns[1])]
        found[f"{way} {delay}"] = summary(trials)
    found["an ordinary step, without delay"] = round(float(np.median(usual)), 2)
    real = [read(n) for n in names if n.startswith("live/ahead")]
    found["real time"] = summary([trial(r["actions"], r["stages"], np.flatnonzero(np.diff(r["plan"], prepend=-1))[1:].tolist()) for r in real])
    hand, off = Hand(), {True: [], False: []}                                  # cm from the cube to where the right hand closes, as in report/aim.py
    for r in real:
        off[bool((r["stages"] == 4).any())].append(100*float(np.linalg.norm(np.subtract(hand.closes(r["actions"])[1:], r["cube"]))))
    found["real time"]["hand_closes_cm_beside_the_cube"] = dict(succeeded=spread(off[True]), failed=spread(off[False]))

    # the same networks at the same positions, with and without a delay
    with (Path(file).parent/"trials.csv").open(newline="", encoding="utf-8") as f:
        table = list(csv.DictReader(f))
    def of(test, way, delay=""):
        return {(r["seed"], r["position"]): r for r in table if r["test"].startswith(test) and r["way"] == way and r["delay_s"] == delay}
    live, none, waits = of("real time", "ahead"), of("fixed", "none", "0.0"), of("real time", "wait")
    count = lambda rows: {k: sum(int(rows[p][k]) for p in live) for k in ("success", "held_at_the_end")}
    edge = lambda r: 100*min(float(r["x"]), .2-float(r["x"]), float(r["y"])-.4, .6-float(r["y"]))             # cm inside the training square
    failed = [p for p, r in live.items() if r["success"] == "0"]
    found["the 300 trials in real time"] = {
        "real time": count(live), "no delay": count(none), "ahead 0.2 s": count(of("fixed", "ahead", "0.2")), "ahead 0.5 s": count(of("fixed", "ahead", "0.5")), "failed": len(failed),
        "also failed without delay": sum(none[p]["success"] == "0" for p in failed), "farthest from the edge in cm": round(max(edge(live[p]) for p in failed), 2)}
    found["failures without delay, farthest from the edge in cm"] = round(max(edge(r) for r in none.values() if r["success"] == "0"), 2)
    found["seed 0, positions 0 to 99, in real time"] = {
        way: dict(success=sum(int(r["success"]) for r in rows), median_seconds_until_handed_over=round(float(np.median([float(r["handed_over_s"]) for r in rows if r["success"] == "1"])), 2))
        for way, rows in (("ahead", [live[p] for p in waits]), ("wait", list(waits.values())))}
    Path(file).write_text(json.dumps(found, indent=1)+"\n", encoding="utf-8")
    return found


if __name__ == "__main__":
    if len(sys.argv) not in (2, 3):
        raise SystemExit(__doc__)
    print(json.dumps(main(*sys.argv[1:]), indent=1))
