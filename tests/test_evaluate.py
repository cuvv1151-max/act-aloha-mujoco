import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from act import demos, evaluate
from act.cell import GRAIN, STEPS, Cell, replay
from tests.tools import PICTURE, draws

CUBES = [(.05, .45), (.18, .58), (.1, .5)]


class Oracle(torch.nn.Module):
    """A policy that recites the script. It tells the trials apart by the colour picture, the steps by counting."""

    def __init__(self, cell, cubes, chunk):
        super().__init__()
        self.at, self.chunk = torch.nn.Parameter(torch.zeros(1)), chunk
        self.moves = np.array([demos.script(cell.model, c)[0] for c in cubes])*GRAIN
        self.calls = 0

    def act(self, image, joints):
        t, self.calls = self.calls*self.chunk, self.calls+1
        plan = np.zeros((len(image), self.chunk, 14))
        part = self.moves[:, t:t+self.chunk]
        plan[:, :part.shape[1]] = part
        return torch.from_numpy(plan)


@draws
class RolloutTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cell = Cell()
        cls.pool = evaluate.crew(2, PICTURE)

    @classmethod
    def tearDownClass(cls):
        cls.pool.terminate()

    def test_a_rollout_is_the_same_as_an_unbroken_replay(self):
        for chunk in (100, 150):                                                # 150 leaves a short last round
            record = evaluate.rollout(Oracle(self.cell, CUBES, chunk), CUBES, chunk, self.pool)
            for cube, actions, stages, end in zip(CUBES, record["actions"], record["stages"], record["ends"]):
                self.assertTrue((replay(self.cell, cube, actions) == stages).all())
                self.assertTrue((self.cell.cube == end).all())
                self.assertEqual(stages[-1], 4)
            again = evaluate.play(record["actions"], CUBES, self.pool)
            self.assertTrue((again["stages"] == record["stages"]).all() and (again["ends"] == record["ends"]).all())

    def test_nearest_demonstration(self):
        known = [(.1, .5), (.18, .57)]
        record = evaluate.nearest(CUBES, known, self.pool)
        want = [demos.script(self.cell.model, known[k])[0] for k in (0, 1, 0)]
        self.assertTrue((record["actions"] == np.array(want)).all())
        self.assertEqual(record["stages"][2, -1], 4)                            # the very same place

    def test_store(self):
        with tempfile.TemporaryDirectory() as d:
            record = evaluate.scripted(CUBES[:1], self.pool)
            evaluate.store(Path(d)/"a"/"x.npz", CUBES[:1], record)
            with np.load(Path(d)/"a"/"x.npz") as f:
                self.assertEqual(f["actions"].shape, (1, STEPS, 14))
                self.assertEqual(f["cubes"].tolist(), [list(CUBES[0])])


if __name__ == "__main__":
    unittest.main()
