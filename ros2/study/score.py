"""The three verdicts of ros2/plan.md and the tables around them.

    python -m ros2.study.score OUT              # the folder that ros2/study/run.py filled; writes OUT/results.json

A trial succeeds when the left hand touches the cube off the table at some step, as in ACT's code. held: it still holds
the cube at the last step. Intervals: the positions are drawn again 5000 times, with the seeds averaged.
"""
import csv
import json
import sys
from pathlib import Path

import numpy as np

from act.cell import FPS
from act.score import spread

LATE = 10, 25, 50                                                   # steps of 20 ms
CASES = [("none", 0), *((way, late) for late in LATE for way in ("wait", "ahead", "rewind"))]
JUDGED, BAND, FLOOR, PACE = 25, 5., 90., (49.5, 50.5)               # PACE: steps a second that count as 50 Hz


def outcome(stages):
    return dict(success=(stages == 4).any(1), held=stages[:, -1] == 4)


def describe(rows):
    rows = np.atleast_2d(np.asarray(rows, float))
    return dict(percent=round(100*float(rows.mean()), 2), interval=[float(v) for v in spread(rows)], seeds=[round(100*float(r.mean()), 2) for r in rows])


def late_trials(folder, seed, way, late):
    parts = []
    for file in sorted((Path(folder)/"late"/f"standard-{seed}").glob(f"{way}-{late}-[0-9][0-9][0-9].npz")):
        with np.load(file) as f:
            parts.append({k: f[k] for k in ("cubes", "stages")})
    return {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}


def live_trials(folder):
    """{name: record} of one launch in real time, and {name: what the policy wrote down about its looks}."""
    records, looks = {}, {}
    for file in sorted(Path(folder).glob("*-[0-9][0-9][0-9].npz")):
        with np.load(file) as f:
            records[file.stem] = {k: f[k] for k in f.files}
    with (Path(folder)/"looks.csv").open(newline="") as f:
        for episode, step, _, _, _, came, began, ended, _ in csv.reader(f):
            looks.setdefault(episode, []).append((int(step), int(came), int(began), int(ended)))
    return records, looks


def times(records, looks):
    """Milliseconds: from one step to the next, and from the moment of a picture until the arms follow the plan made from it."""
    gaps, drift, parts = [], [], dict(picture=[], thinking=[], whole=[])
    for name, r in records.items():
        when = r["when"]/1e6
        gaps.append(np.diff(when))
        drift.append(when[-1]-when[0]-1000/FPS*(len(when)-1))
        turns = when[np.flatnonzero(np.diff(r["plan"], prepend=-1))]          # when the arms turn to another plan
        for step, came, start, end in looks.get(name, []):
            followed = turns[turns > end/1e6]
            if when[0] <= end/1e6 and len(followed):                # not of an attempt that was broken off, and not too late for the trial
                seen = when[step-int(r["start"])]
                parts["picture"].append(came/1e6-seen)
                parts["thinking"].append((end-start)/1e6)
                parts["whole"].append(followed[0]-seen)
    of = lambda v: dict({f"p{q}": round(float(np.percentile(v, q)), 2) for q in (50, 95, 99)}, max=round(float(np.max(v)), 2), n=len(v)) if len(v) else dict(n=0)
    gaps = np.concatenate(gaps)
    return dict(from_step_to_step=of(gaps), percent_over_25_ms=round(100*float((gaps > 25).mean()), 3), behind_after_a_trial=of(drift),
                **{k: of(v) for k, v in parts.items()})


def main(out):
    out = Path(out)
    result = dict(same=json.loads((out/"same.json").read_text()))
    seeds = [k for k in range(3) if (out/"late"/f"standard-{k}").exists()]
    won = {case: [outcome(late_trials(out, k, *case)["stages"]) for k in seeds] for case in CASES}
    rows = lambda case, which: np.array([w[which] for w in won[case]], float)
    result["late"] = {f"{way} {late}": dict({w: describe(rows((way, late), w)) for w in ("success", "held")},
                                            seconds=round(late_trials(out, seeds[0], way, late)["stages"].shape[1]/FPS, 2)) for way, late in CASES}
    live = {}
    for folder in sorted((out/"live").iterdir()):
        records, looks = live_trials(folder)
        stages = np.array([r["stages"] for r in records.values()])
        live[folder.name] = dict(outcome(stages), times=times(records, looks), done=[int((s == 4).argmax()) for s in stages if (s == 4).any()],
                                 steps=sum(len(r["when"])-1 for r in records.values()), seconds=sum((r["when"][-1]-r["when"][0])/1e9 for r in records.values()))
    joined = {way: {w: np.concatenate([v[w] for k, v in live.items() if k.startswith(way)]) for w in ("success", "held")} for way in ("ahead", "wait")
              if any(k.startswith(way) for k in live)}
    result["live"] = {way: dict({w: describe(v) for w, v in d.items()}, trials=len(d["success"]),
                                steps_per_second=round(float(sum(v["steps"] for k, v in live.items() if k.startswith(way))/sum(v["seconds"] for k, v in live.items() if k.startswith(way))), 3),
                                median_seconds_until_handed_over=round(float(np.median([s for k, v in live.items() if k.startswith(way) for s in v["done"]] or [np.nan]))/FPS, 2))
                      for way, d in joined.items()}
    result["times"] = {k: v["times"] for k, v in live.items()}
    for title, which in (("verdicts", "success"), ("verdicts_if_held_at_the_end", "held")):
        ahead, none, rewind = (rows(case, which) for case in (("ahead", JUDGED), ("none", 0), ("rewind", JUDGED)))
        loss, gain, real = describe(ahead-none), describe(ahead-rewind), result["live"]["ahead"][which]
        result[title] = {
            "1 the nodes act exactly as the network alone": dict(numbers_that_differ=result["same"]["numbers_that_differ"],
                                                                 holds=result["same"]["numbers_that_differ"] == 0 and result["same"]["stages_that_differ"] == 0),
            "2a thinking ahead costs less than 5 points at 0.5 s": dict(loss, holds=bool(loss["interval"][0] > -BAND)),
            "2b leaving out the steps that have gone by is better": dict(gain, holds=bool(gain["interval"][0] > 0 and min(gain["seeds"]) > 0)),
            "3 at 50 Hz on the laptop more than 90 % succeed": dict(real, holds=bool(real["interval"][0] > FLOOR and PACE[0] < result["live"]["ahead"]["steps_per_second"] < PACE[1]))}
    (out/"results.json").write_text(json.dumps(result, indent=1)+"\n", encoding="utf-8")
    return result


if __name__ == "__main__":
    found = main(sys.argv[1])
    for title in ("verdicts", "verdicts_if_held_at_the_end"):
        print(title)
        for name, v in found[title].items():
            print("  ", name, {k: x for k, x in v.items() if k != "holds"}, "HOLDS" if v["holds"] else "FAILS")
