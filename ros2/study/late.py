"""What a late answer of the policy does to a trial. Simulation without ROS, so that the delay is the same at every look.

    python -m ros2.study.late WEIGHTS OUT --ways none:0 wait:25 ahead:25 rewind:25 [--part test]

    none    the answer is there at once
    wait    the policy looks when its plan is finished, and the arms hold still until the next one comes
    ahead   it looks so early that the next plan comes just in time, and the robot leaves out the steps that have gone by
    rewind  the same, but the robot starts the new plan from its first step

A trial ends HOLD steps after the last plan. Schedule and Plans are those of the ROS 2 nodes.
"""
import argparse
import json
from copy import copy
from pathlib import Path
from time import time

import numpy as np
import torch
from act_policy.schedule import Schedule
from aloha_sim.plans import Plans

from act import evaluate
from act.cell import OPEN, SHUT, START, whole
from act.evaluate import crew, store
from act.train import load

from . import HERE, ROOT

HOLD, BLOCK = 50, 100                                               # steps at the end; positions in one file
REST = whole(np.array([*START[:6], (START[6]-SHUT)/(OPEN-SHUT)]*2))


def options(way, late):
    return dict(lead=late if way in ("ahead", "rewind") else 0, stamped=way != "rewind")


def think(model, joints, images, batch):
    """(steps, trials, 14)"""
    device, out = next(model.parameters()).device, []
    for i in range(0, len(images), batch):
        image = torch.from_numpy(np.stack(images[i:i+batch])).to(device)
        out.append(whole(model.act(image, torch.from_numpy(np.stack(joints[i:i+batch])).float().to(device)).cpu().numpy()))
    return np.concatenate(out).transpose(1, 0, 2)


def rollout(model, cubes, way, late, pool, batch=10):
    """{actions, stages, ends, looks} of trials in which every answer takes late steps."""
    schedule, plans, step, coming = Schedule(0, **options(way, late)), Plans(np.repeat(REST[None], len(cubes), 0)), 0, None
    actions, stages, looks = [], [], []
    states, joints, images = zip(*pool.map(evaluate._start, cubes, 1))
    while True:
        if coming and step == coming[1]:
            seen, _, answer = coming
            keep, first = schedule.plan(seen, step, len(answer))
            plans.add(step if first is None else first, answer[:keep], step)
            coming = None
        if coming is None and schedule.next is not None and step >= schedule.next:
            coming = step, step+late, think(model, joints, images, batch)
            looks.append(step)
            continue
        if coming:                                                  # will the next look be due as soon as the answer is there?
            until, ahead = coming[1], copy(schedule)
            ahead.plan(coming[0], until, len(coming[2]))
            look = ahead.next is not None and ahead.next <= until
        elif schedule.next is not None:
            until, look = schedule.next, True
        else:
            until, look = plans.found[-1][0]+len(plans.found[-1][1])+HOLD, False
        moves = np.stack([plans.at(s)[0] for s in range(step, until)], 1)
        done, ends, states, joints, images = zip(*pool.map(evaluate._go, [(s, a, not look) for s, a in zip(states, moves)], 1))
        actions.append(moves)
        stages.append(np.array(done, np.int8))
        step = until
        if schedule.next is None and coming is None:
            return dict(actions=np.concatenate(actions, 1), stages=np.concatenate(stages, 1), ends=np.array(ends), looks=np.array(looks))


NAMES = dict(none="没有延迟", wait="停下来等", ahead="边做边想", rewind="从头执行")


def run(weights, out, ways, cubes, workers, batch=10, tell=print, size=()):
    """One file for every way and every BLOCK positions. Files that are there already are left alone."""
    todo = [(way, late, k) for way, late in ways for k in range(0, len(cubes), BLOCK) if not (Path(out)/f"{way}-{late}-{k:03d}.npz").exists()]
    if todo:
        model = load(weights, "cuda" if torch.cuda.is_available() else "cpu")
        with crew(workers, *([size] if size else [])) as pool:
            began = time()
            for n, (way, late, k) in enumerate(todo, 1):
                some = [tuple(c) for c in cubes[k:k+BLOCK]]
                record = rollout(model, some, way, late, pool, batch)
                store(Path(out)/f"{way}-{late}-{k:03d}.npz", some, record)
                s = record["stages"]
                tell(f"{NAMES[way]}，晚 {late/50:.1f} 秒，位置 {k} 到 {k+len(some)-1}：成功 {100*(s == 4).any(1).mean():.0f}%，最后还拿着 {100*(s[:, -1] == 4).mean():.0f}%"
                     f"（{n}/{len(todo)}，还要约 {(time()-began)/n*(len(todo)-n)/60:.0f} 分钟）")


if __name__ == "__main__":
    import os
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("weights")
    p.add_argument("out")
    p.add_argument("--ways", nargs="+", required=True)
    p.add_argument("--part", default="dev")
    p.add_argument("--workers", type=int, default=os.cpu_count())
    p.add_argument("--threads", type=int, default=0, help="of the network, 0 for PyTorch's choice")
    p.add_argument("--small", action="store_true", help="small pictures and few positions")
    a = p.parse_args()
    places = json.loads((HERE/"positions.json" if a.part == "test" else ROOT/"results"/"positions.json").read_text())[a.part]
    if a.threads:
        torch.set_num_threads(a.threads)
    ways = [(w.split(":")[0], int(w.split(":")[1])) for w in a.ways]
    run(a.weights, a.out, ways, places[:4] if a.small else places, a.workers, tell=lambda text: print("   ", text, flush=True), size=(60, 80, 256) if a.small else ())
