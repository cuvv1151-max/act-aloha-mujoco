"""Let policies act on given cube positions and record every trial.

All trials advance together: worker processes simulate and render, this process runs the network on a batch of images.
The policy looks, plans a chunk of actions, and the arms carry out its first steps without looking again.

The record of a trial holds its actions, so that it can be played again without the network.
"""
import multiprocessing as mp
from pathlib import Path

import numpy as np
import torch

from .cell import HEIGHT, STEPS, WIDTH, Cell, replay, whole
from .demos import script

_cell = None


def crew(workers, size=(HEIGHT, WIDTH)):
    """Processes that simulate. Each keeps one Cell; a trial's state travels with the job."""
    return mp.get_context("spawn").Pool(workers, _open, (size,))


def _open(size):
    global _cell
    _cell = Cell(*size)


def _start(cube):
    joints = _cell.reset(cube)
    return _cell.state(), joints, _cell.image()


def _go(job):
    state, actions, last = job
    _cell.restore(state)
    stages = [_cell.step(a) for a in actions]
    return stages, _cell.cube, _cell.state(), _cell.joints(), None if last else _cell.image()


def _play(job):
    cube, actions = job
    return replay(_cell, cube, actions), _cell.cube


def _script(cube):
    return script(_cell.model, cube)[0]


def rollout(model, cubes, execute, pool, batch=50):
    """{actions, stages, ends} of a network that looks again after every execute steps."""
    n, device = len(cubes), next(model.parameters()).device
    actions, stages = np.empty((n, STEPS, 14), np.int16), np.empty((n, STEPS), np.int8)
    states, joints, images = zip(*pool.map(_start, cubes, 1))
    for t in range(0, STEPS, execute):
        steps = slice(t, min(t+execute, STEPS))
        for i in range(0, n, batch):
            image = torch.from_numpy(np.stack(images[i:i+batch])).to(device)
            seen = torch.from_numpy(np.stack(joints[i:i+batch])).float().to(device)
            actions[i:i+batch, steps] = whole(model.act(image, seen).cpu().numpy())[:, :steps.stop-t]
        out = pool.map(_go, [(s, a, steps.stop == STEPS) for s, a in zip(states, actions[:, steps])], 1)
        done, ends, states, joints, images = zip(*out)
        stages[:, steps] = done
    return dict(actions=actions, stages=stages, ends=np.array(ends))


def play(actions, cubes, pool):
    """The same record for actions that are fixed beforehand."""
    stages, ends = zip(*pool.map(_play, list(zip(cubes, actions)), 1))
    return dict(actions=actions, stages=np.array(stages), ends=np.array(ends))


def scripted(cubes, pool):
    """The script that made the demonstrations: it knows where the cube is."""
    return play(np.array(pool.map(_script, cubes, 1)), cubes, pool)


def nearest(cubes, known, pool):
    """Repeats the demonstration whose cube lay nearest: what pure memory would achieve."""
    known = np.asarray(known)
    moves = np.array(pool.map(_script, known, 1))
    return play(moves[[int(np.linalg.norm(known-c, axis=1).argmin()) for c in np.asarray(cubes)]], cubes, pool)


def store(path, cubes, record):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    part = path.with_suffix(".part.npz")
    np.savez_compressed(part, cubes=np.asarray(cubes), **record)
    part.replace(path)
