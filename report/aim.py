"""Where the right hand means to close, in every recorded trial. An analysis added after the results were known.

    python -m report.aim [RECORDS]          # writes results/aim.csv and results/aim.json

The script closes the hand exactly at the cube. A policy has to find that place in the picture, so the distance between
the two says how well it saw the cube. The place comes from the actions alone: the joint targets at the step at which
the right gripper is told to be half shut, put through the arm's kinematics. No physics and no network is needed.

The cube is 4 cm wide. With an error of more than LIMIT, the point between the finger tips lies outside the cube.
"""
import csv
import json
import sys
from pathlib import Path

import mujoco
import numpy as np

from act.cell import GRAIN, SCENE
from act.demos import POSITIONS, ROOT, TOOL

HALF, LIMIT = .5, .02
SQUARE = np.array([[0, .4], [.2, .6]])                          # the corners of the training square, in metres


class Hand:
    def __init__(self):
        self.model = mujoco.MjModel.from_xml_path(str(SCENE))
        self.data, self.link = mujoco.MjData(self.model), self.model.body("vx300s_right/gripper_link").id

    def closes(self, actions):
        """(step, x, y) of the first closing of the right hand, or None if it never closes."""
        grip = actions[:, 13]*GRAIN
        opened = np.flatnonzero(grip > HALF)
        shut = np.flatnonzero(grip[opened[0]:] <= HALF) if len(opened) else []
        if not len(shut):
            return None
        step = opened[0]+shut[0]
        self.data.qpos[8:14] = actions[step, 7:13]*GRAIN
        mujoco.mj_kinematics(self.model, self.data)
        return int(step), *(self.data.xpos[self.link]+self.data.xmat[self.link].reshape(3, 3)@TOOL)[:2]


def percent(wins):
    return round(100*float(np.mean(wins)), 1) if len(wins) else None


def summary(cubes, hands, steps, won, held):
    """One setting on one part: (n, 2) cubes and hands, (n,) steps and outcomes."""
    off = np.linalg.norm(hands-cubes, axis=1)
    near = off <= LIMIT
    return dict(trials=len(off), median_mm=round(1000*float(np.median(off)), 1), closes_at_step=round(float(steps.mean()), 1),
                within_limit=percent(near), success_within=percent(won[near]), held_within=percent(held[near]), success_beyond=percent(won[~near]))


def outward(points, edge):
    """How far points lie beyond an edge of the square: 0 x low, 1 y low, 2 x high, 3 y high. Negative is inside."""
    return SQUARE[0, edge]-points[:, edge] if edge < 2 else points[:, edge-2]-SQUARE[1, edge-2]


def edges(cubes, hands, won):
    """For cubes beyond exactly one edge, by their distance from it: where the hand closes, measured from that edge."""
    far = np.stack([outward(cubes, e) for e in range(4)], 1)
    one = (far > 0).sum(1) == 1
    edge = far.argmax(1)
    hand = np.stack([outward(hands, e) for e in range(4)], 1)[np.arange(len(edge)), edge]
    cube, rows = far.max(1), []
    for low in range(4):
        some = one & (cube > low/100) & (cube <= (low+1)/100+1e-9)
        place = round(100*float(hand[some].mean()), 2) if some.any() else None
        rows.append(dict(cube_outside_cm=[low, low+1], trials=int(some.sum()), hand_outside_cm=place, success=percent(won[some])))
    return rows


def inside(cubes, won):
    """Success by the distance to the nearest edge of the square."""
    depth = np.minimum(cubes-SQUARE[0], SQUARE[1]-cubes).min(1)
    return [dict(cm_from_the_edge=[low, high], trials=int(some.sum()), success=percent(won[some]))
            for low, high in ((0, 1), (1, 2), (2, 10)) for some in [(depth >= low/100) & (depth < high/100+1e-9*(high == 10))]]


def main(folder=ROOT/"records", out=ROOT/"results", positions=None):
    positions = positions or json.loads(POSITIONS.read_text())
    hand, n, rows, pooled = Hand(), len(positions["test"]), [], {}
    for file in sorted(Path(folder).glob("*.npz")):
        if file.stem.startswith("trial"):
            continue
        with np.load(file) as f:
            cubes, actions, stages = f["cubes"], f["actions"], f["stages"]
        found = [hand.closes(moves) for moves in actions]
        if None in found:
            raise SystemExit(f"{file.stem}: a hand that never closes; its distance to the cube is not defined")
        steps, hands = np.array([f[0] for f in found]), np.array([f[1:] for f in found])
        for i, (cube, place) in enumerate(zip(cubes, hands)):
            rows.append([file.stem, "test" if i < n else "outside", i if i < n else i-n, *cube, steps[i], *place.round(4), round(float(np.hypot(*(place-cube))), 4)])
        name = file.stem.rpartition("-")[0] or file.stem
        pooled.setdefault(name, []).append((cubes, hands, steps, (stages == 4).any(1), stages[:, -1] == 4))
    result = dict(limit_mm=1000*LIMIT)
    for part, some in (("test", slice(0, n)), ("outside", slice(n, None))):
        joined = {name: [np.concatenate([seed[k][some] for seed in seeds]) for k in range(5)] for name, seeds in pooled.items()}
        result[part] = {name: summary(*five) for name, five in joined.items()}
        seen = [five for name, five in joined.items() if name != "script"]
        result[part]["all but the script"] = summary(*(np.concatenate(k) for k in zip(*seen)))
        for name, (cubes, hands, _, won, _) in joined.items():
            result[part][name]["by_place"] = inside(cubes, won) if part == "test" else edges(cubes, hands, won)
    with (Path(out)/"aim.csv").open("w", newline="") as f:
        csv.writer(f, lineterminator="\n").writerows([["policy", "part", "position", "x", "y", "closes_at_step", "hand_x", "hand_y", "off_by"], *rows])
    (Path(out)/"aim.json").write_text(json.dumps(result, indent=1)+"\n", encoding="utf-8")
    return result


if __name__ == "__main__":
    for part, table in main(*map(Path, sys.argv[1:2])).items():
        if part in ("test", "outside"):
            print(part)
            for name, d in table.items():
                print(f"  {name:20} off by {d['median_mm']:5.1f} mm (median), closes at step {d['closes_at_step']}; within 2 cm {d['within_limit']} %, "
                      f"of these succeed {d['success_within']} %, of the others {d['success_beyond']} %")
