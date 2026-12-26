import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from act import score


def stages(best, last=None, steps=400):
    out = np.zeros(steps, np.int8)
    out[100:] = best
    out[-1] = best if last is None else last
    return out


class ScoreTest(unittest.TestCase):
    def test_outcome(self):
        ever, end = score.outcome(np.array([stages(4), stages(4, 0), stages(3)]))
        self.assertEqual(ever.tolist(), [True, True, False])
        self.assertEqual(end.tolist(), [True, False, False])

    def test_interval_agrees_with_the_formula(self):
        rng = np.random.default_rng(0)
        rows = np.repeat(rng.random((1, 500)) < .9, 3, 0)                       # three seeds that agree everywhere
        p = rows.mean()
        half = 196*np.sqrt(p*(1-p)/500)
        low, high = score.spread(rows)
        self.assertAlmostEqual(low, 100*p-half, delta=.5)
        self.assertAlmostEqual(high, 100*p+half, delta=.5)
        free = rng.random((3, 500)) < .9                                        # independent seeds: narrower
        self.assertLess(np.diff(score.spread(free))[0], .7*(high-low))
        apart = np.array([[1]*500, [1]*500, [0]*500])                           # seeds that disagree completely
        self.assertEqual(np.diff(score.spread(apart))[0], 0)
        self.assertEqual(score.spread(apart, seeds_too=True), [0, 100])

    def make(self, a, b, c, n=500):
        """Policies that fail at the first positions."""
        rows = lambda ps: np.array([np.arange(n) >= n*(1-p) for p in ps])
        return dict(standard=rows(a), chunk10=rows(b), nocvae=rows(c))

    def test_verdicts(self):
        holds = lambda won: [v["holds"] for v in score.verdicts(won).values()]
        self.assertEqual(holds(self.make((.9, .9, .9), (.6, .6, .6), (.91, .9, .89))), [True, True, True])
        self.assertEqual(holds(self.make((.82, .82, .82), (.6, .6, .6), (.82, .82, .82))), [False, True, True])   # 82 +- 3.4
        self.assertEqual(holds(self.make((.9, .9, .9), (.6, .6, .92), (.9, .9, .9))), [True, False, True])        # one seed against
        self.assertEqual(holds(self.make((.9, .9, .9), (.6, .6, .6), (.86, .86, .86))), [True, True, False])      # -4, reaches past -5
        self.assertEqual(holds(self.make((.9, .9, .9), (.6, .6, .6), (.99, .99, .99))), [True, True, False])      # better by 9 is a change too

    def test_tables_and_trials(self):
        positions = dict(test=[[.1, .5], [.2, .6]], outside=[[.22, .5]])
        cubes = np.array(positions["test"]+positions["outside"])
        names = [f"{s}-{k}" for s in score.SETTINGS for k in score.SEEDS]+list(score.FIXED)
        with tempfile.TemporaryDirectory() as d:
            for name in names:
                best = (4, 2, 0) if name.startswith("chunk10") else (4, 4, 1)
                last = (4, 0, 1) if name.startswith("nocvae") else best         # lets go of the second cube
                np.savez(Path(d)/f"{name}.npz", cubes=cubes, stages=np.array([stages(*b) for b in zip(best, last)]), ends=np.zeros((3, 3)), actions=np.zeros(1))
            records = score.read(d, positions)
            result = score.tables(records, positions)
            self.assertEqual(result["test"]["chunk10"]["percent"], 50)
            self.assertEqual(result["test"]["chunk10"]["got_as_far_as"], {0: 0, 1: 0, 2: 3, 3: 0, 4: 3})
            self.assertEqual(result["outside"]["standard"]["percent"], 0)
            self.assertEqual(result["test"]["script"]["trials"], 2)
            self.assertEqual(result["test"]["standard minus nearest"]["percent"], 0)
            self.assertEqual(result["test"]["nocvae"]["percent"], 100)
            self.assertEqual(result["test"]["nocvae"]["held_at_the_end"]["percent"], 50)
            for title, change in (("verdicts", 0), ("verdicts_if_held_at_the_end", -50)):
                self.assertEqual([v["percent"] for v in result[title].values()], [100, 50, change])
            json.dumps(result)
            rows = score.trials(records, positions)
            self.assertEqual(len(rows), 1+3*len(names))
            self.assertEqual(rows[1][:9], ["standard-0", "test", 0, .1, .5, 4, 4, 100, 100])
            self.assertEqual(rows[3][:7], ["standard-0", "outside", 0, .22, .5, 1, 1])
            np.savez(Path(d)/"script.npz", cubes=cubes[::-1], stages=np.zeros((3, 400), np.int8), ends=np.zeros((3, 3)))
            with self.assertRaises(SystemExit):
                score.read(d, positions)


if __name__ == "__main__":
    unittest.main()
