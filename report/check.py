"""A second look at the results by a program that shares no code with act/.

    python -m report.check act_results.zip          # writes results/check.json

It checks the archive's fingerprints and the positions, plays every recorded trial again in MuJoCo from its actions
alone, judges it by its own reading of the contacts, and works the rates and their intervals out anew. Then it compares
all of it with the archive and with results/results.json.
"""
import hashlib
import io
import json
import multiprocessing as mp
import os
import sys
import zipfile
from pathlib import Path

import mujoco
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
RED, TABLE = "red_box", "table"
LEFT, RIGHT = "vx300s_left/10_left_gripper_finger", "vx300s_right/10_right_gripper_finger"
HOME = [0, -.96, 1.16, 0, -.3, 0, .02239, -.02239]
SETTINGS, SEEDS = ("standard", "chunk10", "nocvae", "standard25"), 3
model = data = names = None


def setup():
    global model, data, names
    model = mujoco.MjModel.from_xml_path(str(ROOT/"assets"/"bimanual_viperx_transfer_cube.xml"))
    data = mujoco.MjData(model)
    names = [mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, g) for g in range(model.ngeom)]


def again(job):
    """(stage after every action, where the cube ends) from the start position and the stored whole numbers."""
    (x, y), actions = job
    mujoco.mj_resetData(model, data)
    data.qpos[:] = [*HOME, *HOME, x, y, .05, 1, 0, 0, 0]
    data.ctrl[:] = [*HOME, *HOME]
    mujoco.mj_forward(model, data)
    stages = np.empty(len(actions), np.int8)
    for t, row in enumerate(actions):
        for arm in (0, 1):
            *angles, grip = row[7*arm:7*arm+7]*1e-4
            finger = grip*(.058-.01844)+.01844
            for k, target in enumerate([*angles, finger, -finger]):
                low, high = model.actuator_ctrlrange[8*arm+k]
                data.ctrl[8*arm+k] = min(max(target, low), high)
        for _ in range(10):
            mujoco.mj_step(model, data)
        mujoco.mj_kinematics(model, data)
        mujoco.mj_comPos(model, data)
        mujoco.mj_collision(model, data)
        touched = {frozenset((names[c.geom1], names[c.geom2])) for c in data.contact}
        lifted = frozenset((RED, TABLE)) not in touched
        stages[t] = 3+lifted if frozenset((RED, LEFT)) in touched else 1+lifted if frozenset((RED, RIGHT)) in touched else 0
    return stages, data.qpos[16:19].copy()


def interval(rows, draws=20000, seed=1):
    """The interval of act/score.py by another way: random weights on the positions instead of drawn positions."""
    per_place = np.asarray(rows, float).reshape(-1, np.shape(rows)[-1]).mean(0)
    weights = np.random.default_rng(seed).multinomial(len(per_place), np.full(len(per_place), 1/len(per_place)), draws)
    return (100*np.percentile(weights@per_place/len(per_place), (2.5, 97.5))).round(2).tolist()


def main(archive, places=None):
    places = places or json.loads((ROOT/"results"/"positions.json").read_text())
    cubes, n = np.array(places["test"]+places["outside"]), len(places["test"])
    bad, won, held, compared, differ, shift = [], {}, {}, 0, [], 0.
    with zipfile.ZipFile(archive) as z:
        prints = json.loads(z.read("manifest.json"))
        bad = [k for k, v in prints.items() if hashlib.sha256(z.read(k)).hexdigest() != v]
        with mp.get_context("spawn").Pool(os.cpu_count(), setup) as pool:
            for name in sorted(k for k in prints if k.startswith("records/") and not k.startswith("records/trial")):
                with np.load(io.BytesIO(z.read(name))) as f:
                    record = {k: f[k] for k in f.files}
                short = Path(name).stem
                if not np.array_equal(record["cubes"], cubes):
                    raise SystemExit(f"{short}: other positions")
                stages, ends = map(np.array, zip(*pool.imap(again, zip(cubes, record["actions"]), 8)))
                rows = np.flatnonzero((stages != record["stages"]).any(1))
                differ += [f"{short} {i}" for i in rows]
                shift, compared = max(shift, float(np.abs(ends-record["ends"]).max())), compared+len(cubes)
                won[short], held[short] = stages.max(1) == 4, stages[:, -1] == 4
                print(f"{short:12} {100*won[short][:n].mean():6.2f} % {100*won[short][n:].mean():6.2f} %   {len(rows)} trials differ", flush=True)
    mean = lambda rows: dict(percent=round(100*float(np.mean(rows)), 2), interval=interval(rows))
    result = dict(files_changed=bad, trials=compared, trials_that_differ=differ, largest_shift_of_the_cube_in_metres=shift)
    for title, table in (("verdicts", won), ("verdicts_if_held_at_the_end", held)):
        per = {s: np.array([table[f"{s}-{k}"] for k in range(SEEDS)], float) for s in SETTINGS}
        tests = {k: v[:, :n] for k, v in per.items()}
        gain, loss = tests["standard"]-tests["chunk10"], tests["nocvae"]-tests["standard"]
        found = {"1": mean(tests["standard"]), "2": dict(mean(gain), seeds=(100*gain.mean(1)).round(2).tolist()), "3": mean(loss)}
        found["1"]["holds"] = found["1"]["interval"][0] > 80
        found["2"]["holds"] = found["2"]["interval"][0] > 0 and min(found["2"]["seeds"]) > 0
        found["3"]["holds"] = found["3"]["interval"][0] > -5 and found["3"]["interval"][1] < 5
        result[title] = found
        result["test" if table is won else "test_held"] = {k: mean(v) for k, v in tests.items()}
        result["outside" if table is won else "outside_held"] = {k: mean(v[:, n:]) for k, v in per.items()}
    stored = ROOT/"results"/"results.json"
    if stored.exists():
        theirs = json.loads(stored.read_text())
        close = lambda a, b: a["holds"] == b["holds"] and abs(a["percent"]-b["percent"]) < .011 and np.abs(np.subtract(a["interval"], b["interval"])).max() < .5
        result["same_verdicts"] = all(close(v, result[title][k[0]]) for title in ("verdicts", "verdicts_if_held_at_the_end") for k, v in theirs[title].items())
    print(json.dumps({k: v for k, v in result.items() if k != "trials_that_differ"}, indent=1))
    return result


if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit(__doc__)
    (ROOT/"results"/"check.json").write_text(json.dumps(main(sys.argv[1]), indent=1)+"\n", encoding="utf-8")
