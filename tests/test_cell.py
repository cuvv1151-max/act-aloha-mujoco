import io
import unittest

import numpy as np
from PIL import Image

from act import demos
from act.cell import GRAIN, STEPS, Cell, replay, whole
from tests.tools import PICTURE, draws, folder


class CellTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cell = Cell()
        cls.cube = (.13, .47)
        cls.actions, cls.error = demos.script(cls.cell.model, cls.cube)
        cls.stages = replay(cls.cell, cls.cube, cls.actions)

    def test_script_hands_the_cube_over(self):
        self.assertEqual(self.stages[-1], 4)
        self.assertGreater(self.cell.cube[2], .2)                               # it hangs in the left hand
        self.assertEqual(np.flatnonzero(self.stages)[0], 150)                   # the right hand closes from step 130
        first = [int((self.stages >= k).argmax()) for k in (1, 2, 4)]
        self.assertEqual(first, sorted(first))
        self.assertLess(self.error, 1e-4)

    def test_script_works_in_every_corner_that_is_tested(self):
        for x in (-.04, .24):
            for y in (.36, .64):
                actions = demos.script(self.cell.model, (x, y))[0]
                self.assertEqual(replay(self.cell, (x, y), actions)[-1], 4, (x, y))
                self.assertLess(np.abs(actions[:, [3, 10]]).max()*GRAIN, np.pi/3)       # no forearm turns over
                self.assertLess(np.abs(np.diff(actions.astype(int), axis=0)).max()*GRAIN, .05)

    def test_neighbouring_places_get_similar_demonstrations(self):
        """A policy that averages between two demonstrations must not end up between two postures of the wrist."""
        for x in np.linspace(-.04, .24, 8):
            line = np.array([demos.script(self.cell.model, (x, y))[0] for y in np.linspace(.36, .64, 15)])*GRAIN
            self.assertLess(np.abs(np.diff(line, axis=0)).max(), .5, x)

    def test_an_episode_repeats_exactly(self):
        end = self.cell.cube if (replay(self.cell, self.cube, self.actions) == self.stages).all() else None
        replay(self.cell, self.cube, self.actions)
        self.assertTrue((self.cell.cube == end).all())

    def test_a_saved_state_goes_on_exactly_in_another_cell(self):
        replay(self.cell, self.cube, self.actions)
        end, cells = self.cell.cube, (Cell(), Cell())
        cells[0].reset(self.cube)
        stages, state = [], cells[0].state()
        for k, t in enumerate(range(0, STEPS, 25)):
            cell = cells[k % 2]
            cell.restore(state)
            stages += [cell.step(a) for a in self.actions[t:t+25]]
            state = cell.state()
        self.assertTrue((np.array(stages) == self.stages).all())
        self.assertTrue((cell.cube == end).all())

    def test_joints_are_the_measured_counterpart_of_an_action(self):
        joints = self.cell.reset(self.cube)
        for _ in range(100):
            self.cell.step(whole(joints))                                       # hold the start pose
        self.assertLess(np.abs(self.cell.joints()-joints)[[0, 1, 2, 3, 4, 5, 7, 8, 9, 10, 11, 12]].max(), .03)
        for t, a in enumerate(self.actions):                                    # arms and fingers follow the targets
            self.cell.step(a)
        self.assertLess(np.abs(self.cell.joints()-self.actions[-1]*GRAIN)[7:].max(), .05)

    def test_whole_numbers(self):
        self.assertEqual(whole(np.array([.12344, -.12346, 9])).tolist(), [1234, -1235, 32000])
        self.assertEqual(self.actions.dtype, np.int16)
        self.assertLess(np.abs(self.actions).max(), 32000)


@draws
class RecordTest(unittest.TestCase):
    def test_a_recorded_demonstration_plays_again(self):
        with np.load(folder()/"train_00.npz") as f:
            d = {k: f[k] for k in f.files}
        cell = Cell(*PICTURE)
        joints = [cell.reset(d["cube"])]
        for t, a in enumerate(d["actions"]):
            if t % 100 == 0:
                a0, a1 = np.r_[0, d["ends"]][t:t+2]
                self.assertTrue((np.asarray(Image.open(io.BytesIO(d["png"][a0:a1].tobytes()))) == cell.image()).all())
            self.assertEqual(cell.step(a), d["stages"][t])
            joints.append(cell.joints())
        self.assertTrue((np.array(joints[:-1], np.float32) == d["joints"]).all())
        self.assertEqual(d["stages"][-1], 4)
        cell.close()


if __name__ == "__main__":
    unittest.main()
