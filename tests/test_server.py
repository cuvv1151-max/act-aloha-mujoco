import contextlib
import subprocess
import sys
import tempfile
import unittest
from hashlib import sha256
from pathlib import Path
from unittest import mock

import numpy as np

from act import server


class ServerTest(unittest.TestCase):
    def test_rule_for_the_number_of_steps(self):
        self.assertEqual(server.pick({10000: 88, 20000: 90, 40000: 89}), 10000)
        self.assertEqual(server.pick({10000: 87, 20000: 90, 40000: 91}), 20000)
        self.assertEqual(server.pick({10000: 50, 20000: 70, 40000: 90}), 40000)
        self.assertEqual(server.pick({10000: 95, 20000: 90, 40000: 80}), 10000)

    def chosen(self, held):
        """Experiment.choose with given shares of trials in which the cube is still held at the end."""
        with tempfile.TemporaryDirectory() as d:
            lab, trained = server.Experiment(), []
            lab.base = Path(d)

            def record(name, policy, cubes, execute, pool):
                stages = np.zeros((100, 400), np.int8)
                stages[:, 300], stages[:held[int(name.split("-")[1])], -1] = 4, 4
                return dict(stages=stages)
            lab.train = lambda runs, title: trained.append(runs[0][3:])
            lab.record, lab.crew = record, contextlib.nullcontext
            steps = lab.choose()
            self.assertEqual(lab.choose(), steps)                               # read from the file, not trained again
            return steps, trained

    def test_the_trial_goes_on_only_while_it_improves(self):
        first = (40000, (10000, 20000))
        self.assertEqual(self.chosen({10000: 80, 20000: 90, 40000: 91}), (20000, [first]))
        self.assertEqual(self.chosen({10000: 60, 20000: 80, 40000: 90, 80000: 91}), (40000, [first, (80000, ())]))
        self.assertEqual(self.chosen({10000: 60, 20000: 80, 40000: 90, 80000: 97}), (80000, [first, (80000, ())]))
        self.assertEqual(self.chosen({10000: 60, 20000: 88, 40000: 91, 80000: 89}), (40000, [first, (80000, ())]))

    def test_weights_are_checked(self):
        with tempfile.TemporaryDirectory() as d:
            bad, good = Path(d)/"bad", Path(d)/"good"
            bad.write_bytes(b"something else")
            good.write_bytes(b"the weights")
            mark = sha256(b"the weights").hexdigest()[:8]
            target = Path(d)/"data"/"w.pth"
            with self.assertRaises(SystemExit):
                server.fetch(target, {bad.as_uri(): mark, (Path(d)/"missing").as_uri(): mark})
            self.assertFalse(target.exists())
            server.fetch(target, {bad.as_uri(): mark, good.as_uri(): mark})
            self.assertEqual(target.read_bytes(), b"the weights")
            good.unlink()
            server.fetch(target, {good.as_uri(): mark})                         # there already: nothing is fetched

    def trains(self, breaks):
        """Runs Experiment.train with a stand-in for act.train that breaks the given number of times."""
        with tempfile.TemporaryDirectory() as d:
            lab, started = server.Experiment(small=True), []
            lab.base = Path(d)
            real = subprocess.Popen

            def start(command, **more):
                self.assertEqual(command[1:3], ["-m", "act.train"])
                run, steps = Path(command[3]), command[command.index("--steps")+1]
                started.append(run.name)
                bad = run.name == "b-0" and started.count("b-0") <= breaks
                code = "raise SystemExit('broken on purpose')" if bad else f"open(r'{run/('step'+steps+'.pt')}', 'w').close()"
                return real([sys.executable, "-c", code], **more)
            with mock.patch.object(server.subprocess, "Popen", start), mock.patch.object(server.time, "sleep"), \
                    mock.patch.dict(server.LABEL, a="a", b="b"):
                runs = [("a-0", 0, {}, 5, ()), ("b-0", 0, dict(chunk=10), 5, ())]
                lab.train(runs, "test")
                first = list(started)
                lab.train(runs, "test")                                         # nothing left to do
                self.assertEqual(started, first)
            return started

    def test_a_broken_training_is_started_again(self):
        self.assertEqual(self.trains(0), ["a-0", "b-0"])
        self.assertEqual(self.trains(2), ["a-0", "b-0", "b-0", "b-0"])
        with self.assertRaises(SystemExit):
            self.trains(3)

    def test_cores(self):
        self.assertGreaterEqual(server.cores(), 1)


if __name__ == "__main__":
    unittest.main()
