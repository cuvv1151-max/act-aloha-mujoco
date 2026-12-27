"""Tests that need ROS 2:   python ros2/study/run.py --test   (inside the environment: python -m unittest ros2.study.test_nodes)"""
import faulthandler
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from contextlib import suppress
from dataclasses import asdict
from pathlib import Path
from unittest import mock

import numpy as np
import psutil
import rclpy
import torch
from aloha_sim import wire
from aloha_sim.robot import REST, Robot
from diagnostic_msgs.msg import DiagnosticStatus
from rclpy.executors import SingleThreadedExecutor
from rclpy.parameter import Parameter
from sensor_msgs.msg import JointState
from std_srvs.srv import Trigger
from trajectory_msgs.msg import JointTrajectory

from act import demos
from act.cell import Cell, replay
from act.model import ACT, Config

CUBE = (.1, .5)


class WireTest(unittest.TestCase):
    def test_actions_survive_the_way(self):
        actions = np.random.default_rng(0).integers(-32000, 32000, (100, 14)).astype(np.int16)
        message = wire.trajectory(actions, "trial", 12345)
        self.assertEqual((wire.step_of(message.header.stamp), message.header.frame_id), (12345, "trial"))
        np.testing.assert_array_equal(wire.actions_of(message), actions)
        order = np.random.default_rng(1).permutation(14)                       # the same joints in another order
        message.joint_names = [message.joint_names[i] for i in order]
        for p in message.points:
            p.positions = [p.positions[i] for i in order]
        np.testing.assert_array_equal(wire.actions_of(message), actions)

    def test_other_trajectories_are_refused(self):
        def broken(change):
            message = wire.trajectory(np.zeros((3, 14), np.int16), "trial")
            change(message)
            with self.assertRaises(ValueError):
                wire.actions_of(message)
        broken(lambda m: m.joint_names.pop())
        broken(lambda m: m.joint_names.reverse() or m.joint_names.__setitem__(0, "elbow"))
        broken(lambda m: m.points.clear())
        broken(lambda m: setattr(m.points[1].time_from_start, "nanosec", 45*10**6))
        broken(lambda m: setattr(m.points[2], "positions", [0.]*13))
        broken(lambda m: setattr(m.points[2], "positions", [float("nan")]*14))

    def test_what_the_policy_gets(self):
        cell = Cell()
        cell.reset(CUBE)
        for a in demos.script(cell.model, CUBE)[0][:150]:
            cell.step(a)
        np.testing.assert_array_equal(wire.observation(wire.joint_state(150, cell.data.qpos[:16])), cell.joints())
        image = np.random.default_rng(0).integers(0, 255, (6, 8, 3), np.uint8)
        np.testing.assert_array_equal(wire.pixels(wire.picture(3, image)), image)


class RobotTest(unittest.TestCase):
    """The robot alone, with a hand-written policy."""

    def setUp(self):
        rclpy.init()
        self.folder = Path(tempfile.mkdtemp())
        self.robot, self.other = Robot(), rclpy.create_node("other")
        self.out = self.other.create_publisher(JointTrajectory, "arms/joint_trajectory", 10)
        self.ended, self.states = {}, []
        self.other.create_subscription(DiagnosticStatus, "outcome", lambda m: self.ended.__setitem__(m.name, m), 10)
        self.other.create_subscription(JointState, "joint_states", lambda m: self.states.append(wire.step_of(m.header.stamp)), 1000)
        self.asks = self.other.create_client(Trigger, "reset")
        self.executor = SingleThreadedExecutor()
        for node in (self.robot, self.other):
            self.executor.add_node(node)
        self.until(lambda: self.asks.service_is_ready() and self.out.get_subscription_count())

    def tearDown(self):
        self.robot.stop()
        self.executor.shutdown()
        self.robot.destroy_node()
        self.other.destroy_node()
        rclpy.shutdown()
        shutil.rmtree(self.folder, ignore_errors=True)

    def until(self, true, seconds=20):
        end = time.monotonic()+seconds
        while not true() and time.monotonic() < end:
            self.executor.spin_once(timeout_sec=.05)
        self.assertTrue(true())

    def begin(self, name, **values):
        self.robot.realtime = values.pop("realtime", False)
        self.robot.set_parameters([Parameter(k, value=v) for k, v in dict(cube=list(CUBE), episode=name, log=str(self.folder), **values).items()])
        answer = self.asks.call_async(Trigger.Request())
        self.until(answer.done)
        self.assertTrue(answer.result().success)

    def record(self, name):
        self.until(lambda: name in self.ended)
        with np.load(self.folder/f"{name}.npz") as f:
            return {k: f[k] for k in f.files}

    def test_a_script_hands_the_cube_over(self):
        moves = demos.script(Cell().model, CUBE)[0]
        self.begin("one", length=400)
        self.out.publish(wire.trajectory(moves[:100], "one"))
        for k in (100, 200, 300):                                              # with the moment that they belong to
            self.until(lambda: self.robot.step-self.robot.start == k)
            self.out.publish(wire.trajectory(moves[k:k+100], "one", self.robot.start+k))
        found = self.record("one")
        np.testing.assert_array_equal(found["actions"], moves)
        np.testing.assert_array_equal(found["stages"], replay(Cell(), CUBE, moves))
        self.assertEqual((self.ended["one"].level, self.ended["one"].message), (DiagnosticStatus.OK, "left hand holds it"))
        self.assertLessEqual(set(range(self.robot.start, self.robot.start+401)), set(self.states))

    def test_late_plans_in_real_time(self):
        rows = np.arange(100, dtype=np.int16)[:, None].repeat(14, 1)
        self.begin("late", length=60, realtime=True)
        self.until(lambda: self.robot.step-self.robot.start >= 10)             # nobody has said anything yet: the arms hold still
        self.out.publish(wire.trajectory(rows, "late", self.robot.start))
        found = self.record("late")
        begin = int(np.flatnonzero(found["plan"] == 0)[0])
        self.assertGreaterEqual(begin, 10)
        np.testing.assert_array_equal(found["actions"][:begin], REST[None].repeat(begin, 0))
        np.testing.assert_array_equal(found["actions"][begin:, 0], np.arange(begin, 60))   # the first steps had gone by
        self.assertAlmostEqual(float(np.median(np.diff(found["when"])))/1e6, 20, delta=1)

    def test_plans_for_another_trial_and_after_the_end(self):
        rows = np.ones((40, 14), np.int16)
        self.begin("a", length=30)
        self.out.publish(wire.trajectory(rows*5, "old"))                       # from the trial before
        self.out.publish(wire.trajectory(rows*7, "a"))
        self.assertTrue((self.record("a")["actions"] == 7).all())
        self.out.publish(wire.trajectory(rows*9, "a"))                         # after its end
        self.begin("b", length=30)
        self.out.publish(wire.trajectory(rows*3, "b"))
        self.assertTrue((self.record("b")["actions"] == 3).all())

    def test_a_reset_in_the_middle(self):
        rows = np.ones((20, 14), np.int16)
        self.begin("half", length=60)
        self.out.publish(wire.trajectory(rows, "half"))
        self.until(lambda: self.robot.step-self.robot.start == 20)
        self.begin("whole", length=20)
        self.out.publish(wire.trajectory(rows*2, "whole"))
        self.assertTrue((self.record("whole")["actions"] == 2).all())
        self.assertFalse((self.folder/"half.npz").exists())


class ProcessTest(unittest.TestCase):
    """The nodes as programs of their own, with a tiny network and grey pictures."""

    def setUp(self):
        faulthandler.dump_traceback_later(240, exit=True)                      # says where it hangs, instead of hanging
        self.running, self.folder = [], Path(tempfile.mkdtemp())
        self.log, self.weights, self.places = ((self.folder/name).as_posix() for name in ("log", "net.pt", "places.json"))
        torch.manual_seed(0)
        config = Config(chunk=100, width=32, hidden=64, encoder=1, height=60, image_width=80)
        torch.save(dict(config=asdict(config), model=ACT(config).state_dict()), self.weights)
        Path(self.places).write_text('{"dev": [[0.1, 0.5], [0.05, 0.45], [0.15, 0.55]]}')

    def tearDown(self):
        for process in self.running:
            self.stop(process)
        shutil.rmtree(self.folder, ignore_errors=True)
        faulthandler.cancel_dump_traceback_later()

    def start(self, *command):
        process = subprocess.Popen([shutil.which("ros2") or "ros2", *command], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, encoding="utf-8", errors="replace",
                                   stdin=subprocess.DEVNULL)
        process.lines = []
        process.reader = threading.Thread(target=lambda: process.lines.extend(process.stdout), daemon=True)
        process.reader.start()
        self.running.append(process)
        return process

    def node(self, package, name, **values):
        return self.start("run", package, name, "--ros-args", *(x for k, v in values.items() for x in ("-p", f"{k}:={v}")))

    def stop(self, process):
        """Without a warning, as when the power fails."""
        if process.poll() is None:
            for p in (*psutil.Process(process.pid).children(recursive=True), process):
                with suppress(psutil.NoSuchProcess):
                    p.kill()
        process.wait(20)
        process.reader.join(20)
        if not process.reader.is_alive():
            process.stdout.close()

    def record(self, k):
        with np.load(Path(self.log)/f"dev-{k:03d}.npz") as f:
            return {name: f[name] for name in f.files}

    def until(self, true, seconds=90):
        end = time.monotonic()+seconds
        while not true() and time.monotonic() < end:
            time.sleep(.1)
        self.assertTrue(true(), "".join(line for p in self.running for line in p.lines[-15:]))

    def assertGone(self, nodes):
        left = []
        for p in psutil.wait_procs(nodes, timeout=15)[1]:
            with suppress(psutil.NoSuchProcess):
                left.append(f"{p.pid} (started by {p.ppid()}): {' '.join(p.cmdline())[:200]}")
                p.kill()
        self.assertEqual(left, [])

    def test_the_policy_dies_and_comes_back(self):
        self.node("aloha_sim", "robot", length=900, log=self.log)
        self.node("aloha_sim", "camera", height=60, width=80, blank="true")
        policy = self.node("act_policy", "policy", weights=self.weights, lead=25, log=self.log)
        trials = self.node("act_bringup", "trials", positions=self.places, part="dev", count=2, log=self.log)
        looks = Path(self.log)/"looks.csv"
        self.until(lambda: looks.exists() and looks.read_text().count("\n") >= 2)
        self.stop(policy)
        time.sleep(2.5)                                                        # longer than a plan lasts
        self.node("act_policy", "policy", weights=self.weights, lead=25, log=self.log)
        self.assertEqual(trials.wait(90), 0, "".join(line for p in self.running for line in p.lines[-15:]))
        first, second = (sorted({int(p) for p in self.record(k)["plan"] if p >= 0}) for k in range(2))
        self.assertGreater(max(np.diff(first)), 100)                           # the arms came to the end of the last plan, stood still and went on
        self.assertGreaterEqual(len(second), 5)
        held = self.record(0)["actions"][first[np.diff(first).argmax()]+100:first[np.diff(first).argmax()+1]]
        self.assertTrue((held == held[0]).all())

    def test_the_launch_file_leaves_nothing_behind(self):
        launch = self.start("launch", "act_bringup", "handover.launch.py", f"weights:={self.weights}", f"positions:={self.places}", f"log:={self.log}", "part:=dev", "length:=100",
                            "count:=2", "height:=60", "width:=80", "blank:=true", "camera_every:=4", "threads:=1", "lead:=25")
        self.until((Path(self.log)/"dev-000.npz").exists)
        nodes = psutil.Process(launch.pid).children(recursive=True)
        self.assertGreaterEqual(len(nodes), 4)
        self.assertEqual(launch.wait(60), 0, "".join(launch.lines[-20:]))
        self.assertGone(nodes)
        self.assertEqual(sorted(f.name for f in Path(self.log).iterdir()), ["dev-000.npz", "dev-001.npz", "looks.csv"])
        self.assertTrue((self.record(1)["plan"] >= 0).any())

    def test_all_end_when_the_policy_ends(self):
        launch = self.start("launch", "act_bringup", "handover.launch.py", f"weights:={self.weights}", f"positions:={self.places}", f"log:={self.log}", "part:=dev", "length:=3000",
                            "height:=60", "width:=80", "blank:=true", "threads:=1")
        self.until((Path(self.log)/"looks.csv").exists)
        nodes = psutil.Process(launch.pid).children(recursive=True)
        policy = [p for p in nodes if "act_policy" in " ".join(p.cmdline())]
        self.assertTrue(policy)
        for p in policy:
            p.kill()
        launch.wait(60)
        self.assertGone(nodes)
        self.assertFalse(list(Path(self.log).glob("*.npz")))                   # no record of a trial that the policy could not finish


class HangTest(unittest.TestCase):
    """run.py starts a program in the place of ros2 that never ends."""

    def attempt(self, code, count):
        from ros2.study import run
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as folder:
            folder = Path(folder)
            e = run.Experiment(small=True, blank=True)
            e.out, e.log, e.limits, e.threads, e.weights = folder, folder/"nodes.log", (3, 2), 1, {0: "none"}
            (folder/"ros2.py").write_text(code)
            start = subprocess.Popen
            with mock.patch.object(run.subprocess, "Popen", lambda command, **more: start([sys.executable, str(folder/"ros2.py"), *command[1:]], **more)), mock.patch.object(run, "say"):
                begin = time.monotonic()
                try:
                    e.launch("trial", folder/"log", 0, count)
                    return "done", time.monotonic()-begin, e.log.read_text()
                except SystemExit as problem:
                    return str(problem), time.monotonic()-begin, e.log.read_text()

    def test_it_hangs_after_the_last_trial(self):
        code = "import sys, time, pathlib\nlog = pathlib.Path([a for a in sys.argv if a.startswith('log:=')][0][5:])\nfor k in range(2): (log/f'test-{k:03d}.npz').write_text(''); print('trial', flush=True)\ntime.sleep(1000)"
        said, seconds, log = self.attempt(code, 2)
        self.assertEqual(said, "done")
        self.assertLess(seconds, 15)
        self.assertIn("0 trials left", log)

    def test_it_never_begins(self):
        said, seconds, log = self.attempt("import time\nprint('hello', flush=True)\ntime.sleep(1000)", 1)
        self.assertIn("没有跑完", said)
        self.assertLess(seconds, 60)
        self.assertEqual(log.count("1 trials left"), 5)


if __name__ == "__main__":
    unittest.main()
