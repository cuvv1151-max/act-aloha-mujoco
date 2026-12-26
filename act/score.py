"""Success rates, intervals and the three verdicts, from the records of the trials.

    python -m act.score [RECORDS] [--out results]

A trial succeeds when the left hand touches the cube off the table at some step: reward 4, the criterion of ACT's own
code. A brief touch is enough for that, so everything is also worked out by a stricter one: the left hand still holds
the cube at the last step.

Intervals: the test positions are drawn again 5000 times, the same ones for every policy, with the three seeds of a
setting averaged. A second interval also draws the seeds again; with three seeds it is wide and only a warning.
"""
import argparse
import csv
import json
from pathlib import Path

import numpy as np

from .demos import POSITIONS, ROOT

SETTINGS = {"standard": "ACT, 100 steps at a time", "chunk10": "10 steps at a time", "nocvae": "without the CVAE",
            "standard25": "ACT, looks again after 25 of its 100 steps"}
FIXED = {"nearest": "replays the nearest demonstration", "script": "the script itself"}
SEEDS, DRAWS = (0, 1, 2), 5000
FLOOR, BAND = 80., 5.                          # verdict 1: lower end above FLOOR %; verdict 3: within BAND points


def outcome(stages):
    """(success as in ACT's code, held at the end) for every trial."""
    return (stages == 4).any(1), stages[:, -1] == 4


def spread(rows, draws=DRAWS, seeds_too=False, seed=0):
    """95 % interval, in percent, of the mean of rows (seeds, positions)."""
    rng, rows = np.random.default_rng(seed), np.asarray(rows, float)
    means = np.empty(draws)
    for k in range(draws):
        some = rows[rng.integers(len(rows), size=len(rows))] if seeds_too else rows
        means[k] = some.mean(0)[rng.integers(rows.shape[1], size=rows.shape[1])].mean()
    return [round(100*v, 2) for v in np.percentile(means, (2.5, 97.5))]


def describe(rows):
    """One setting: rows (seeds, positions) of successes."""
    return dict(percent=round(100*rows.mean(), 2), interval=spread(rows), with_seeds=spread(rows, seeds_too=True),
                seeds=[round(100*r.mean(), 2) for r in rows])


def verdicts(won):
    """won: {setting: (seeds, positions) booleans} on the test positions."""
    a, b, c = (won[k].astype(float) for k in ("standard", "chunk10", "nocvae"))
    first, second, third = describe(a), describe(a-b), describe(c-a)
    return {
        "1 standard ACT succeeds in more than 80 %": dict(first, holds=bool(first["interval"][0] > FLOOR)),
        "2 100 steps at a time beat 10": dict(
            second, holds=bool(second["interval"][0] > 0 and min(second["seeds"]) > 0)),
        "3 leaving out the CVAE changes at most 5 points": dict(
            third, holds=bool(third["interval"][0] > -BAND and third["interval"][1] < BAND))}


def read(folder, positions):
    """{name: record}, after checking that every record holds exactly the locked positions."""
    folder, out = Path(folder), {}
    cubes = np.array(positions["test"]+positions["outside"])
    for name in [f"{s}-{k}" for s in SETTINGS for k in SEEDS]+list(FIXED):
        with np.load(folder/f"{name}.npz") as f:
            out[name] = {k: f[k] for k in f.files}
        if not np.array_equal(out[name]["cubes"], cubes) or out[name]["stages"].shape != (len(cubes), 400):
            raise SystemExit(f"{name}: these are not the locked positions")
    return out


def tables(records, positions):
    n, parts = len(positions["test"]), {}
    for part, rows in (("test", slice(0, n)), ("outside", slice(n, None))):
        parts[part] = {}
        for name, seeds in [(s, SEEDS) for s in SETTINGS]+[(s, None) for s in FIXED]:
            stages = [records[f"{name}-{k}" if seeds else name]["stages"][rows] for k in seeds or (0,)]
            ever, end = (np.array(x) for x in zip(*map(outcome, stages)))
            best = np.array([s.max(1) for s in stages])
            parts[part][name] = dict(describe(ever), held_at_the_end=describe(end),
                                     got_as_far_as={int(k): int((best == k).sum()) for k in range(5)}, trials=ever.size)
    out = {}
    for which, title in enumerate(("verdicts", "verdicts_if_held_at_the_end")):
        won = {s: np.array([outcome(records[f"{s}-{k}"]["stages"])[which] for k in SEEDS]) for s in SETTINGS}
        out[title] = verdicts({s: w[:, :n] for s, w in won.items()})
        memory = outcome(records["nearest"]["stages"])[which].astype(float)
        for part, rows in (("test", slice(0, n)), ("outside", slice(n, None))):
            better = describe(won["standard"][:, rows]-memory[rows])
            parts[part].setdefault("standard minus nearest", {}).update({"held_at_the_end": better} if which else better)
    return dict(out, **parts)


def trials(records, positions):
    """One row per trial."""
    n, rows = len(positions["test"]), []
    for name, r in records.items():
        for i, (cube, stages, end) in enumerate(zip(r["cubes"], r["stages"], r["ends"])):
            first = [int((stages >= k).argmax()) if (stages >= k).any() else "" for k in range(1, 5)]
            rows.append([name, "test" if i < n else "outside", i if i < n else i-n, *cube, stages.max(), stages[-1], *first, *end.round(4)])
    return [["policy", "part", "position", "x", "y", "best_stage", "last_stage", "step_of_stage_1", "step_of_stage_2",
             "step_of_stage_3", "step_of_stage_4", "end_x", "end_y", "end_z"], *rows]


def main(folder=ROOT/"records", out=ROOT/"results"):
    positions = json.loads(POSITIONS.read_text())
    records, out = read(folder, positions), Path(out)
    result = tables(records, positions)
    (out/"results.json").write_text(json.dumps(result, indent=2)+"\n", encoding="utf-8")
    with (out/"trials.csv").open("w", newline="") as f:
        csv.writer(f, lineterminator="\n").writerows(trials(records, positions))
    for title in ("verdicts", "verdicts_if_held_at_the_end"):
        print(title)
        for name, v in result[title].items():
            print(f"  {name}: {v['percent']} [{v['interval'][0]}, {v['interval'][1]}], seeds {v['seeds']} -> {'HOLDS' if v['holds'] else 'FAILS'}")
    for part in ("test", "outside"):
        print(f"{part:32}success            held at the end")
        for name, v in result[part].items():
            print(f"  {name:24}"+"".join(f"{d['percent']:7.2f} [{d['interval'][0]}, {d['interval'][1]}]  " for d in (v, v["held_at_the_end"])))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("records", nargs="?", default=ROOT/"records", type=Path)
    p.add_argument("--out", default=ROOT/"results", type=Path)
    a = p.parse_args()
    main(a.records, a.out)
