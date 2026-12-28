"""The committed tables of the ROS 2 experiment, from its archive:   python -m report.tables_ros2 ros2_results.zip

ros2/results/trials.csv: every trial. looks.csv: every look in real time, with its delays. The rest is copied.
"""
import csv
import io
import json
import sys
import zipfile
from pathlib import Path

import numpy as np

OUT = Path(__file__).resolve().parent.parent/"ros2"/"results"
CASES = [("none", 0)]+[(way, delay) for delay in (10, 25, 50) for way in ("wait", "ahead", "rewind")]


def main(archive, out=OUT):
    z = zipfile.ZipFile(archive)
    names = sorted(n for n in z.namelist() if n.endswith(".npz"))

    def read(name):
        with np.load(io.BytesIO(z.read(name))) as f:
            return {k: f[k] for k in f.files}

    trials = [["test", "way", "delay_s", "seed", "position", "x", "y", "success", "held_at_the_end", "handed_over_s", "best_stage"]]
    looks = [["run", "trial", "step", "picture_ms", "network_ms", "picture_to_action_ms"]]

    def add(test, way, delay, seed, place, cube, stages):
        won = bool((stages == 4).any())
        trials.append([test, way, delay, seed, place, f"{cube[0]:.4f}", f"{cube[1]:.4f}", int(won), int(stages[-1] == 4), f"{(stages == 4).argmax()/50:.2f}" if won else "", int(stages.max())])

    for name in (n for n in names if n.startswith("same/")):
        r = read(name)
        add("lock-step through ROS 2", "wait", 0, 0, name[-11:-4], r["cube"], r["stages"])
    for seed in range(3):
        for way, delay in CASES:
            for name in (n for n in names if n.startswith(f"late/standard-{seed}/{way}-{delay}-")):
                r = read(name)
                for i, (cube, stages) in enumerate(zip(r["cubes"], r["stages"]), int(name[-7:-4])):
                    add("fixed delay", way, delay/50, seed, f"test-{i:03d}", cube, stages)
    for run in sorted({n.split("/")[1] for n in names if n.startswith("live/")}):
        records = {n.split("/")[-1][:-4]: read(n) for n in names if n.startswith(f"live/{run}/")}
        for name, r in records.items():
            add("real time through ROS 2", run[:-2], "", int(run[-1]), name, r["cube"], r["stages"])
        for name, step, _, _, _, came, began, ended, _ in csv.reader(io.StringIO(z.read(f"live/{run}/looks.csv").decode())):
            r = records[name]
            k, when = int(step)-int(r["start"]), r["when"]
            turns = when[np.flatnonzero(np.diff(r["plan"], prepend=-1))]
            looks.append([run, name, k, *(f"{ns/1e6:.1f}" for ns in (int(came)-when[k], int(ended)-int(began), turns[turns > int(ended)][0]-when[k]))])
    out = Path(out)
    out.mkdir(exist_ok=True)
    for name, rows in (("trials.csv", trials), ("looks.csv", looks)):
        with (out/name).open("w", newline="", encoding="utf-8") as f:
            csv.writer(f, lineterminator="\n").writerows(rows)
    for name in ("results.json", "machine.json", "same.json"):
        (out/name).write_text(json.dumps(json.loads(z.read(name)), indent=1, ensure_ascii=False)+"\n", encoding="utf-8")
    print(f"{len(trials)-1} trials, {len(looks)-1} looks")


if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit(__doc__)
    main(sys.argv[1])
