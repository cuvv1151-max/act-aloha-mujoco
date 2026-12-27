import csv
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from act import demos
from act.cell import Cell, whole
from report import aim

ROOT = Path(__file__).resolve().parent.parent
TABLES = ROOT/"results"/"results.json", ROOT/"results"/"trials.csv"


class AimTest(unittest.TestCase):
    def test_the_script_closes_at_the_cube(self):
        cell, hand = Cell(), aim.Hand()
        for cube in ((.02, .41), (.19, .58), (-.03, .62)):
            step, x, y = hand.closes(demos.script(cell.model, cube)[0])
            self.assertEqual(step, 147)                                        # half way from 130 to 165
            self.assertLess(np.hypot(x-cube[0], y-cube[1]), 1e-3)

    def test_a_hand_that_never_closes(self):
        still = np.zeros((400, 14))
        self.assertIsNone(aim.Hand().closes(whole(still)))                     # never opened
        still[:, 13] = 1
        self.assertIsNone(aim.Hand().closes(whole(still)))                     # never shut

    def test_places(self):
        cubes = np.array([[-.005, .5], [.1, .615], [.235, .5], [.21, .61], [.1, .5]])
        hands = np.array([[.01, .5], [.1, .59], [.2, .5], [.2, .6], [.1, .5]])
        rows = aim.edges(cubes, hands, np.array([True, True, False, True, True]))
        self.assertEqual([r["trials"] for r in rows], [1, 1, 0, 1])            # neither the corner nor the cube inside
        self.assertEqual([r["hand_outside_cm"] for r in rows][:2], [-1, -1])
        self.assertEqual(rows[3], dict(cube_outside_cm=[3, 4], trials=1, hand_outside_cm=0, success=0))
        rows = aim.inside(np.array([[.005, .5], [.1, .585], [.1, .5]]), np.array([False, True, True]))
        self.assertEqual([(r["trials"], r["success"]) for r in rows], [(1, 0), (1, 100), (1, 100)])

    def test_tables(self):
        places = dict(test=[[.05, .45], [.12, .55]], outside=[[.21, .5]])
        cubes = np.array(places["test"]+places["outside"])
        moves = np.array([demos.script(Cell().model, cubes[0])[0]]*3)          # right for the first cube only
        stages = np.zeros((3, 400), np.int8)
        stages[0, 200:] = 4
        with tempfile.TemporaryDirectory() as d:
            for name in ("standard-0", "standard-1", "nearest", "script", "trial-100"):
                np.savez(Path(d)/f"{name}.npz", cubes=cubes, actions=moves, stages=stages)
            found = aim.main(d, d, places)
            self.assertEqual(len((Path(d)/"aim.csv").read_text().splitlines()), 1+3*4)
            self.assertEqual(json.loads((Path(d)/"aim.json").read_text())["test"]["standard"]["trials"], 4)
        self.assertEqual(found["test"]["all but the script"]["trials"], 2*3)
        half = found["test"]["standard"]
        self.assertAlmostEqual(half["median_mm"], 500*np.hypot(.07, .1), delta=.2)
        self.assertEqual((half["within_limit"], half["success_within"], half["success_beyond"]), (50, 100, 0))


@unittest.skipUnless(all(f.exists() for f in TABLES), "no results yet")
class TablesTest(unittest.TestCase):
    """The committed tables agree with each other, and the figures can be drawn from them."""

    @classmethod
    def setUpClass(cls):
        cls.results = json.loads(TABLES[0].read_text())
        with TABLES[1].open(newline="") as f:
            cls.trials = list(csv.DictReader(f))

    def test_rates_follow_from_the_trials(self):
        self.assertEqual(len(self.trials), 14*700)
        for part in ("test", "outside"):
            for name, stored in self.results[part].items():
                if name == "standard minus nearest":
                    continue
                mine = [r for r in self.trials if r["part"] == part and name in (r["policy"], r["policy"].rpartition("-")[0])]
                self.assertEqual(len(mine), stored["trials"])
                for column, percent in (("best_stage", stored["percent"]), ("last_stage", stored["held_at_the_end"]["percent"])):
                    self.assertAlmostEqual(100*np.mean([r[column] == "4" for r in mine]), percent, delta=.006)

    def test_the_second_look_agrees(self):
        found = json.loads((ROOT/"results"/"check.json").read_text())
        self.assertTrue(found["same_verdicts"])
        self.assertEqual((found["files_changed"], found["trials"]), ([], 14*700))
        for part in ("test", "outside"):
            for name, d in found[part].items():
                self.assertEqual(d["percent"], self.results[part][name]["percent"])

    def test_figures(self):
        try:
            from report import plot
        except ImportError:
            self.skipTest("needs matplotlib")
        with tempfile.TemporaryDirectory() as d:
            plot.main(d)
            for name in ("results.png", "curves.png"):
                self.assertGreater((Path(d)/name).stat().st_size, 50000)


if __name__ == "__main__":
    unittest.main()
