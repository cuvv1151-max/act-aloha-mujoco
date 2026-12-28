"""A second look at the ROS 2 results by a program that shares no code with act/ and ros2/.

    python -m report.check_ros2 ros2_results.zip ros2/results/check.json [FOLDER]

FOLDER keeps what the replays gave, so that the tables can be made again without them.
It checks the archive's fingerprints, the positions and that the delays were as announced, plays every recorded trial
again in MuJoCo from its actions alone, judges it by its own reading of the contacts, and works out the rates, their
intervals, the pace and the delays in real time anew. Then it compares all of it with the archive.
"""
import csv
import hashlib
import io
import json
import multiprocessing as mp
import os
import sys
import zipfile
from pathlib import Path

import numpy as np

from report.check import again, interval, setup

ROOT = Path(__file__).resolve().parent.parent
DELAYS = 10, 25, 50


def expected(way, d):
    """(steps of the looks, length) of a trial of 400 steps in plans of 100, by hand."""
    if way in ("none", "wait"):
        return [k*(100+d) for k in range(4)], 400+4*d+50
    looks, end, done = [0], d+100, 100                              # the first plan begins after d steps of standing still
    while done < 400:
        looks.append(end-d)
        if way == "ahead":                                          # d of its steps have gone by when it comes, and it comes at the old one's end
            done, end = done-d+min(100, 400-done+d), end-d+min(100, 400-done+d)
        else:
            done, end = done-d+min(100, 400-done+d), end+min(100, 400-done+d)
    return looks, end+50


def main(archive, keep=None):
    old = json.loads((ROOT/"results"/"positions.json").read_text())
    new = np.array(json.loads((ROOT/"ros2"/"study"/"positions.json").read_text())["test"])
    dev, won, held = np.array(old["dev"]), {}, {}
    found = dict(files_changed=[], trials_played_again=0, trials_that_differ=[], trials_with_another_outcome=[], cubes_that_end_more_than_1_mm_away=0)
    if keep:
        Path(keep).mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(archive) as z, mp.get_context("spawn").Pool(os.cpu_count(), setup) as pool:
        prints = json.loads(z.read("manifest.json"))
        found["files_changed"] = [k for k, v in prints.items() if hashlib.sha256(z.read(k)).hexdigest() != v]
        def read(name):
            with np.load(io.BytesIO(z.read(name))) as f:
                return {k: f[k] for k in f.files}
        def play(cubes, actions, stages, ends, title):
            kept = Path(keep)/f"{title.replace(' ', '-')}.npz" if keep else None
            if kept and kept.exists():
                with np.load(kept) as f:
                    seen, last = f["stages"], f["ends"]
            else:
                seen, last = map(np.array, zip(*pool.imap(again, zip(cubes, actions), 4)))
                if kept:
                    np.savez_compressed(kept, stages=seen, ends=last)
            differs, won = (seen != stages).any(1), lambda s: np.array([(s == 4).any(1), s[:, -1] == 4])
            found["trials_played_again"] += len(cubes)
            found["trials_that_differ"] += [f"{title} {i}" for i in np.flatnonzero(differs)]
            found["trials_with_another_outcome"] += [f"{title} {i}" for i in np.flatnonzero((won(seen) != won(stages)).any(0))]
            found["cubes_that_end_more_than_1_mm_away"] += int((np.linalg.norm(last-ends, axis=1) > 1e-3).sum())
            return seen
        theirs = json.loads(z.read("results.json"))
        names = sorted(k for k in prints if k.endswith(".npz"))

        # 1: with and without ROS
        ros, direct = [read(k) for k in names if k.startswith("same/")], read("direct.npz")
        cubes, actions = np.array([r["cube"] for r in ros]), np.array([r["actions"] for r in ros])
        if not np.array_equal(cubes, dev[:len(ros)]) or not np.array_equal(cubes, direct["cubes"]):
            raise SystemExit("same: other positions")
        stages = play(cubes, actions, np.array([r["stages"] for r in ros]), np.array([r["end"] for r in ros]), "same")
        found["1"] = dict(trials=len(ros), numbers=int(actions.size), numbers_that_differ=int((actions != direct["actions"]).sum()), stages_that_differ=int((stages != direct["stages"]).sum()))
        found["1"]["holds"] = len(ros) == 100 and actions.shape[1] == 400 and not found["1"]["numbers_that_differ"] and not found["1"]["stages_that_differ"]

        # 2: the fixed delays
        seeds = sorted({k.split("/")[1] for k in names if k.startswith("late/")})
        for way, d in [("none", 0), *((w, d) for d in DELAYS for w in ("wait", "ahead", "rewind"))]:
            rows = []
            for seed in seeds:
                parts = [read(k) for k in names if k.startswith(f"late/{seed}/{way}-{d}-")]
                r = {k: np.concatenate([p[k] for p in parts]) for k in ("cubes", "actions", "stages", "ends")}
                looks, length = expected(way, d)
                if not np.array_equal(r["cubes"], new[:len(r["cubes"])]) or r["actions"].shape[1] != length or any(p["looks"].tolist() != looks for p in parts):
                    raise SystemExit(f"{seed} {way} {d}: other positions, or not the delay that was announced")
                if way in ("none", "wait"):                         # the arms stand still from the look to the answer
                    still = [np.ptp(r["actions"][:, max(0, s-1):s+d], axis=1).max() for s in looks if s]
                    if d and max(still):
                        raise SystemExit(f"{seed} {way} {d}: the arms moved while they should wait")
                rows.append(play(r["cubes"], r["actions"], r["stages"], r["ends"], f"{seed} {way} {d}"))
            won[way, d], held[way, d] = np.array([(s == 4).any(1) for s in rows], float), np.array([s[:, -1] == 4 for s in rows], float)
            print(f"{way:6} {d:2}  {100*won[way, d].mean():6.2f} %  {100*held[way, d].mean():6.2f} %", flush=True)

        # 3: in real time
        live = {}
        for place in sorted({k.split("/")[1] for k in names if k.startswith("live/")}):
            files = [k for k in names if k.startswith(f"live/{place}/")]
            rows, numbers = [read(k) for k in files], [int(k[-7:-4]) for k in files]
            if not np.array_equal([r["cube"] for r in rows], new[numbers]):
                raise SystemExit(f"{place}: other positions")
            stages = play([r["cube"] for r in rows], [r["actions"] for r in rows], np.array([r["stages"] for r in rows]), np.array([r["end"] for r in rows]), place)
            looks = {}
            for row in csv.reader(io.StringIO(z.read(f"live/{place}/looks.csv").decode())):
                looks.setdefault(row[0], []).append([int(v) for v in row[1:]])
            gaps, delays, think, arrive = [], [], [], []
            for r, k in zip(rows, files):
                when = r["when"]
                gaps.append(np.diff(when)/1e6)
                turns = np.flatnonzero(np.r_[r["plan"][:1] >= 0, r["plan"][1:] != r["plan"][:-1]])
                for step, _, _, _, came, began, ended, _ in looks[Path(k).stem]:
                    after = turns[when[turns] > ended]              # the first change of plan after the answer
                    if len(after) and when[0] <= ended <= when[-1]:
                        delays.append((when[after[0]]-when[step-int(r["start"])])/1e6)
                        think.append((ended-began)/1e6)
                        arrive.append((came-when[step-int(r["start"])])/1e6)
            live[place] = dict(positions=numbers, stages=stages, gaps=np.concatenate(gaps), delays=np.array(delays), think=np.array(think), arrive=np.array(arrive))
    ahead = [v for k, v in live.items() if k.startswith("ahead")]
    places = sorted(p for v in ahead for p in v["positions"])
    together = {k: np.concatenate([v[k] for v in ahead]) for k in ahead[0]}
    digits = lambda values, n: np.percentile(values, (50, 95, 99, 100)).round(n).tolist()                  # the median, 95 %, 99 % and the largest
    found["real_time"] = {k: dict(trials=len(v["positions"]), success=round(100*float((v["stages"] == 4).any(1).mean()), 2), held=round(100*float((v["stages"][:, -1] == 4).mean()), 2),
                                  steps=len(v["gaps"]), steps_per_second=round(1000/float(v["gaps"].mean()), 3), step_ms=digits(v["gaps"], 2), steps_over_25_ms=int((v["gaps"] > 25).sum()),
                                  looks=len(v["delays"]), picture_ms=digits(v["arrive"], 1), thinking_ms=digits(v["think"], 1), picture_to_action_ms=digits(v["delays"], 1))
                          for k, v in [*live.items(), ("ahead, all three", together)]}
    pace = 1000/float(together["gaps"].mean())
    mean = lambda rows: dict(percent=round(100*float(np.mean(rows)), 2), interval=interval(rows))
    for title, table, last in (("verdicts", won, False), ("verdicts_if_held_at_the_end", held, True)):
        real = (together["stages"][:, -1] == 4 if last else (together["stages"] == 4).any(1)).astype(float)
        a, b, c = mean(table["ahead", 25]-table["none", 0]), mean(table["ahead", 25]-table["rewind", 25]), mean(real[None])
        a["holds"] = bool(a["interval"][0] > -5)
        b["holds"] = bool(b["interval"][0] > 0 and (table["ahead", 25]-table["rewind", 25]).mean(1).min() > 0)
        c["holds"] = bool(c["interval"][0] > 90 and 49.5 < pace < 50.5 and places == list(range(300)))
        found[title] = {"1": found["1"], "2a": a, "2b": b, "3": c}
        found["late" if table is won else "late_held"] = {f"{w} {d}": dict(mean(v), seeds=(100*v.mean(1)).round(2).tolist()) for (w, d), v in table.items()}
    del found["1"]
    close = lambda x, y: x["holds"] == y["holds"] and ("percent" not in x or bool(abs(x["percent"]-y["percent"]) < .3 and np.abs(np.subtract(x["interval"], y["interval"])).max() < .6))
    found["same_verdicts"] = all(close(v, found[t][k.split()[0]]) for t in ("verdicts", "verdicts_if_held_at_the_end") for k, v in theirs[t].items())
    print(json.dumps({k: v for k, v in found.items() if k != "trials_that_differ"}, indent=1))
    print("trials that differ:", found["trials_that_differ"][:20])
    return found


if __name__ == "__main__":
    if len(sys.argv) not in (3, 4):
        raise SystemExit(__doc__)
    Path(sys.argv[2]).write_text(json.dumps(main(sys.argv[1], *sys.argv[3:]), indent=1)+"\n", encoding="utf-8")
