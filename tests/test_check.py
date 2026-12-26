import hashlib
import json
import tempfile
import unittest
import zipfile
from pathlib import Path
from unittest import mock

import numpy as np

from act import demos, score
from act.cell import Cell, replay
from report import check

PLACES = dict(test=[[.05, .45], [.12, .55]], outside=[[.21, .5]])


class CheckTest(unittest.TestCase):
    def test_it_agrees_with_the_records_and_notices_a_change(self):
        cell, cubes = Cell(), PLACES["test"]+PLACES["outside"]
        good = np.array([demos.script(cell.model, c)[0] for c in cubes])
        missed = good.copy()
        missed[1, :, 8] += 2500                                                 # one arm aims a quarter radian aside
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            for name in [f"{s}-{k}" for s in score.SETTINGS for k in score.SEEDS]+list(score.FIXED):
                actions = missed if name.startswith("chunk10") else good
                stages, ends = zip(*((replay(cell, c, a), cell.cube) for c, a in zip(cubes, actions)))
                stages = np.array(stages)
                if name == "nocvae-1":
                    stages[2, 300] = 0                                          # a record that is not what happens
                np.savez(d/f"{name}.npz", cubes=cubes, actions=actions, stages=stages, ends=ends)
            files = {f"records/{f.name}": f.read_bytes() for f in d.glob("*.npz")}
            prints = {k: hashlib.sha256(v).hexdigest() for k, v in files.items()}
            files["records/script.npz"] += b" "                                 # and one that was changed later
            with zipfile.ZipFile(d/"a.zip", "w") as z:
                for name, content in {**files, "manifest.json": json.dumps(prints)}.items():
                    z.writestr(name, content)
            records = score.read(d, PLACES)
            with mock.patch("builtins.print"):
                found = check.main(d/"a.zip", PLACES)
            theirs = score.tables(records, PLACES)
        self.assertEqual(found["files_changed"], ["records/script.npz"])
        self.assertEqual(found["trials_that_differ"], ["nocvae-1 2"])
        self.assertEqual(found["largest_shift_of_the_cube_in_metres"], 0)
        self.assertEqual(found["trials"], 14*3)
        self.assertEqual(found["test"]["chunk10"]["percent"], 50)
        for title in ("verdicts", "verdicts_if_held_at_the_end"):
            for k, verdict in zip("123", theirs[title].values()):
                self.assertEqual(found[title][k]["percent"], verdict["percent"])
                self.assertEqual(found[title][k]["holds"], verdict["holds"])

    def test_intervals_by_both_ways(self):
        rows = np.random.default_rng(0).random((3, 500)) < [[.9], [.85], [.8]]
        self.assertLess(np.abs(np.subtract(check.interval(rows), score.spread(rows))).max(), .4)


if __name__ == "__main__":
    unittest.main()
