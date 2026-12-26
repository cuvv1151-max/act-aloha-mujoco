"""Scripted demonstrations of the hand-over, found with inverse kinematics.

    python -m act.demos make [--jobs N]     # data/demos/*.npz, 50 for training and 10 for the validation loss

The script knows where the cube lies; the policy that learns from it sees only the camera and the joints.
"""
import argparse
import io
import json
import multiprocessing as mp
import os
from pathlib import Path

import mujoco
import numpy as np

from .cell import HEIGHT, START, STEPS, WIDTH, Cell, whole

ROOT = Path(__file__).resolve().parent.parent
DATA, POSITIONS = ROOT/"data"/"demos", ROOT/"results"/"positions.json"
TOOL = np.array([.155, 0, 0])                 # the point between the finger tips, in the gripper's frame
MEET = np.array([0, .5, .25])                 # where the cube changes hands


def turn(axis, degrees):
    quat, out = np.empty(4), np.empty(9)
    mujoco.mju_axisAngle2Quat(quat, np.array(axis, float), np.radians(degrees))
    mujoco.mju_quat2Mat(out, quat)
    return out.reshape(3, 3)


BASE = np.eye(3), turn((0, 0, 1), 180)        # both grippers level and facing each other
DOWN, SIDE = turn((0, 1, 0), 60), turn((1, 0, 0), 90)
POSTURE = (0, -.4, 1., 0, -.6, 1.57), (0, -.2, .7, 0, .6, 0)       # left and right: where the search for joint angles starts


class Arms:
    """Inverse kinematics by damped least squares."""

    def __init__(self, model):
        self.model, self.data = model, mujoco.MjData(model)
        self.link = [model.body(f"vx300s_{side}/gripper_link").id for side in ("left", "right")]

    def solve(self, arm, point, R, rounds=100):
        """Six joint angles that bring the arm's tool to a pose, and the distance that is left in metres.

        Every search starts from the same posture. All poses of the script are then reached with the forearm turned less
        than a quarter; a search from the last pose can end with it turned over, and the demonstrations would disagree."""
        dof, q, jac = np.arange(6)+8*arm, self.data.qpos, np.empty((6, self.model.nv))
        low, high = self.model.actuator_ctrlrange[dof].T
        q[dof] = POSTURE[arm]
        for _ in range(rounds):
            mujoco.mj_kinematics(self.model, self.data)
            mujoco.mj_comPos(self.model, self.data)
            now = self.data.xmat[self.link[arm]].reshape(3, 3)
            at = self.data.xpos[self.link[arm]]+now@TOOL
            error = np.r_[point-at, .5*np.cross(now.T, R.T).sum(0)]
            if np.abs(error).max() < 1e-5:
                break
            mujoco.mj_jac(self.model, self.data, jac[:3], jac[3:], at, self.link[arm])
            j = jac[:, dof]
            q[dof] = np.clip(q[dof]+np.clip(j.T@np.linalg.solve(j@j.T+1e-5*np.eye(6), error), -.2, .2), low, high)
        return q[dof].copy(), np.linalg.norm(point-at)


def waypoints(cube):
    """For each arm (step, tool position, orientation, gripper opening)."""
    at = np.array([cube[0], cube[1], .017])
    side, down = BASE[0]@SIDE, BASE[1]@DOWN
    left = [(100, MEET-(.12, 0, 0), side, 1), (240, MEET, side, 1), (290, MEET, side, 0), (330, MEET-(.1, 0, 0), side, 0)]
    right = [(90, at+(0, 0, .083), down, 1), (130, at, down, 1), (165, at, down, 0), (200, MEET+(.05, 0, 0), down, 0),
             (220, MEET, down, 0), (290, MEET, down, 0), (315, MEET, down, 1), (360, MEET+(.1, 0, 0), down, 1)]
    return left, right


def script(model, cube):
    """The 400 actions of one demonstration, as whole numbers, and the largest error of the kinematics in metres.
    Between two way-points every joint moves evenly."""
    arms, actions, worst = Arms(model), np.empty((STEPS, 14)), 0.
    for arm, points in enumerate(waypoints(cube)):
        steps, keys = [0], [np.r_[START[8*arm:8*arm+6], 0]]
        for step, point, R, opening in points:
            q, error = arms.solve(arm, point, R)
            steps.append(step)
            keys.append(np.r_[q, opening])
            worst = max(worst, error)
        for j, values in enumerate(np.transpose(keys)):
            actions[:, 7*arm+j] = np.interp(np.arange(1, STEPS+1), steps, values)
    return whole(actions), worst


def png(image):
    from PIL import Image
    out = io.BytesIO()
    Image.fromarray(image).save(out, "PNG", compress_level=1)
    return np.frombuffer(out.getvalue(), np.uint8)


def record(cell, cube, path, steps=STEPS):
    """Play the script and store what the policy will see before each action, together with the action."""
    actions, worst = script(cell.model, cube)
    joints, images, stages = [cell.reset(cube)], [], []
    for a in actions[:steps]:
        images.append(png(cell.image()))
        stages.append(cell.step(a))
        joints.append(cell.joints())
    if steps == STEPS and stages[-1] != 4:
        raise RuntimeError(f"The script fails for the cube at {cube}")
    path.parent.mkdir(parents=True, exist_ok=True)
    part = path.with_suffix(".part.npz")
    np.savez(part, cube=cube, joints=np.array(joints[:-1], np.float32), actions=actions[:steps],
             stages=np.array(stages, np.int8), png=np.concatenate(images), ends=np.cumsum([len(i) for i in images]))
    part.replace(path)
    return worst


def jobs(positions, folder=DATA):
    return [(cube, Path(folder)/f"{part}_{k:02d}.npz") for part in ("train", "val") for k, cube in enumerate(positions[part])]


def _record(job):
    cell = Cell(*job[2])
    record(cell, *job[:2])
    cell.close()
    return job[1].name


def make(workers=None, folder=DATA, positions=None, size=(HEIGHT, WIDTH), tell=None):
    positions = positions or json.loads(POSITIONS.read_text())
    tell = tell or (lambda done, count: print(f"{done} of {count} demonstrations recorded", flush=True))
    todo = [(*j, size) for j in jobs(positions, folder) if not j[1].exists()]
    if todo:
        with mp.get_context("spawn").Pool(min(len(todo), workers or os.cpu_count())) as pool:
            for k, name in enumerate(pool.imap_unordered(_record, todo), 1):
                if k % 10 == 0 or k == len(todo):
                    tell(k, len(todo))
    return len(todo)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("step", choices=["make"])
    p.add_argument("--jobs", type=int)
    make(p.parse_args().jobs)
