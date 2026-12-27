"""Do the nodes move the arms exactly as the same network does without ROS?

    python -m ros2.study.same WEIGHTS RECORDS OUT.json [--threads N] [--blank]

RECORDS holds trials of the launch file with realtime:=false length:=400. Every one is done again in this process, on
this computer, and compared number by number. blank: with the grey picture of the camera node.
A trial that differs is done once more without ROS, to see whether this computer repeats itself at all.
The trials without ROS are kept beside OUT.json, in direct.npz.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from act.cell import STEPS, Cell, whole
from act.train import load


def direct(cell, model, cube, blank=False):
    """A trial of act/evaluate.py, one network pass at a time."""
    c, joints, actions, stages = model.config, cell.reset(cube), [], []
    while len(stages) < STEPS:
        image = np.full((c.height, c.image_width, 3), 128, np.uint8) if blank else cell.image()
        for a in whole(model.act(torch.from_numpy(image[None]), torch.from_numpy(joints[None]).float())[0].numpy())[:STEPS-len(stages)]:
            stages.append(cell.step(a))
            actions.append(a)
        joints = cell.joints()
    return np.array(actions), np.array(stages, np.int8), cell.cube


def main(weights, folder, out, threads=0, blank=False, shadows=None):
    if threads:
        torch.set_num_threads(threads)
    model = load(weights)
    cell, differ, count, stages, apart, trials, itself = Cell(model.config.height, model.config.image_width, shadows), 0, 0, 0, 0., 0, 0
    kept = []
    files = sorted(Path(folder).glob("*-[0-9][0-9][0-9].npz"))
    for file in files:
        with np.load(file) as f:
            theirs = {k: f[k] for k in f.files}
        mine = direct(cell, model, tuple(theirs["cube"]), blank)
        kept.append((theirs["cube"], *mine))
        wrong = int((mine[0] != theirs["actions"]).sum())
        differ, count, trials = differ+wrong, count+mine[0].size, trials+(wrong > 0)
        if wrong:
            itself += int((direct(cell, model, tuple(theirs["cube"]), blank)[0] != mine[0]).any())
        stages, apart = stages+int((mine[1] != theirs["stages"]).sum()), max(apart, float(np.abs(mine[2]-theirs["end"]).max()))
    cell.close()
    found = dict(trials=len(files), numbers=count, numbers_that_differ=differ, stages_that_differ=stages, cube_ends_apart_in_metres=apart,
                 trials_that_differ=trials, of_these_also_differ_between_two_runs_without_ros=itself)
    np.savez_compressed(Path(out).with_name("direct.npz"), names=[f.stem for f in files], **{k: np.array(v) for k, v in zip(("cubes", "actions", "stages", "ends"), zip(*kept))})
    Path(out).write_text(json.dumps(found, indent=1)+"\n", encoding="utf-8")
    return found


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for name in ("weights", "records", "out"):
        p.add_argument(name)
    p.add_argument("--threads", type=int, default=0)
    p.add_argument("--blank", action="store_true")
    a = p.parse_args()
    print(json.dumps(main(a.weights, a.records, a.out, a.threads, a.blank)))
