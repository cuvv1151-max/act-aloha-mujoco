import csv
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from act import train
from act.cell import GRAIN, STEPS, Cell
from act.evaluate import crew, rollout
from act.model import ACT, Config
from tests.tools import PICTURE, TINY, draws, folder


@draws
class DataTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.demos = train.Demos(folder(), "train")

    def test_batch(self):
        image, joints, actions, skip = self.demos.batch([(0, 0), (0, STEPS-3)], 20)
        self.assertEqual(tuple(image.shape), (2, 60, 80, 3))
        self.assertTrue((actions[0].numpy() == self.demos.actions[0, :20]).all())
        self.assertEqual(skip[1].tolist(), [False]*3+[True]*17)
        self.assertTrue((actions[1, :3].numpy() == self.demos.actions[0, -3:]).all())
        self.assertEqual(float(actions[1, 3:].abs().max()), 0)
        self.assertTrue((joints[1].numpy() == self.demos.joints[0, -3]).all())
        with np.load(folder()/"train_00.npz") as f:
            self.assertTrue(np.allclose(self.demos.actions[0], f["actions"]*GRAIN))

    def test_picks_depend_on_the_seed_and_the_step_only(self):
        self.assertEqual(train.picks(1, 5, 50, 8), train.picks(1, 5, 50, 8))
        self.assertNotEqual(train.picks(1, 5, 50, 8), train.picks(2, 5, 50, 8))
        self.assertNotEqual(train.picks(1, 5, 50, 8), train.picks(1, 6, 50, 8))
        many = np.array([p for step in range(2000) for p in train.picks(0, step, 50, 8)])
        self.assertEqual(len({e for e, _ in train.picks(0, 1, 50, 8)}), 8)
        self.assertGreater(np.bincount(many[:, 0]).min(), 250)                  # 320 expected
        self.assertGreater(np.bincount(many[:, 1], minlength=STEPS).min(), 15)  # 40 expected

    def test_batches_come_in_order(self):
        self.assertEqual([(k, v) for k, v in train.ahead(lambda s: s*s, range(3, 40))], [(k, k*k) for k in range(3, 40)])

    def test_scales(self):
        s = self.demos.scales()
        self.assertTrue(np.allclose(s["actions_mean"], self.demos.actions[0].mean(0), atol=1e-5))
        self.assertGreaterEqual(float(s["joints_std"].min()), .0099)


@draws
class TrainTest(unittest.TestCase):
    def setUp(self):
        self.pace = train.LINE, train.CHECK, train.SAVE
        train.LINE, train.CHECK, train.SAVE = 2, 4, 4
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.out = Path(temporary.name)

    def tearDown(self):
        train.LINE, train.CHECK, train.SAVE = self.pace

    @staticmethod
    def rows(run):
        with (run/"log.csv").open() as f:
            return list(csv.DictReader(f))

    def test_a_stopped_run_ends_where_the_other_does(self):
        run = lambda name, **more: train.train(self.out/name, TINY, 3, 12, (8,), folder(), batch=2, prepare=train.settle, **more)
        whole = run("whole")
        run("parts", stop=7)                                                    # the last save is that of step 4
        parts = run("parts")
        for a, b in zip(whole.state_dict().values(), parts.state_dict().values()):
            self.assertTrue(torch.equal(a, b))
        rows = [[{k: v for k, v in r.items() if k != "seconds_per_step"} for r in self.rows(self.out/name)] for name in ("whole", "parts")]
        self.assertEqual(*rows)
        self.assertEqual([r["step"] for r in rows[0]], ["2", "4", "6", "8", "10", "12"])
        self.assertEqual([bool(r["val_l1"]) for r in rows[0]], [False, True]*3)
        again = train.load(self.out/"parts"/"step12.pt")
        self.assertEqual(again.config, TINY)
        self.assertFalse(torch.equal(*(train.load(self.out/"parts"/f"step{k}.pt").head.weight for k in (8, 12))))

    def test_a_folder_of_other_settings_is_refused(self):
        train.train(self.out, TINY, 3, 4, (), folder(), batch=2, prepare=train.settle)
        with self.assertRaises(SystemExit):
            train.train(self.out, TINY, 4, 8, (), folder(), batch=2, prepare=train.settle)

    def test_it_learns_one_demonstration_by_heart(self):
        """The whole chain: from pictures and joints to a hand-over, without the script."""
        train.LINE, train.CHECK, train.SAVE = 50, 1000, 1000
        net = Config(chunk=100, width=128, hidden=512, encoder=1, dropout=0., height=60, image_width=80)
        train.train(self.out, net, 0, 900, (), folder(), rate=1e-4, prepare=train.settle)
        l1 = [float(r["l1"]) for r in self.rows(self.out)]
        self.assertLess(l1[-1], l1[0]/4)
        with np.load(folder()/"train_00.npz") as f, crew(1, PICTURE) as pool:
            record = rollout(train.load(self.out/"step900.pt"), [f["cube"]], 100, pool)
        self.assertEqual(record["stages"].max(), 4)


class WeightsTest(unittest.TestCase):
    def test_imagenet_weights_go_in(self):
        with tempfile.TemporaryDirectory() as d:
            given = {f"{k}": torch.randn_like(v) for k, v in ACT(TINY).eye.state_dict().items()}
            torch.save({**given, "fc.weight": torch.zeros(3), "bn1.num_batches_tracked": torch.tensor(1)}, Path(d)/"w.pth")
            net = ACT(TINY)
            net.eye.load_imagenet(train.imagenet(Path(d)/"w.pth"))
            self.assertTrue(all(torch.equal(v, given[k]) for k, v in net.eye.state_dict().items()))
            with self.assertRaises(RuntimeError):
                net.eye.load_imagenet({k: v for k, v in given.items() if k != "conv1.weight"})

    def test_settings_from_words(self):
        self.assertEqual(train.changed(["chunk=10", "cvae=0", "dropout=0.2"]), Config(chunk=10, cvae=False, dropout=.2))
        with self.assertRaises(KeyError):
            train.changed(["chonk=10"])


if __name__ == "__main__":
    unittest.main()
