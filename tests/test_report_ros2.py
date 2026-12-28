"""The programs behind the ROS 2 report, on a small made-up archive; and the committed tables of the experiment."""
import csv
import hashlib
import json
import tempfile
import unittest
import zipfile
from pathlib import Path
from unittest import mock

import numpy as np

import ros2.study  # noqa: F401 - makes the modules of the nodes importable
from act import demos
from act.cell import STEPS, Cell, replay
from act_policy.schedule import Schedule
from aloha_sim.plans import Plans
from report import check_ros2, joins_ros2, tables_ros2
from ros2.study import late, score

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT/"ros2"/"results"
OLD, NEW = (json.loads(f.read_text()) for f in (ROOT/"results"/"positions.json", ROOT/"ros2"/"study"/"positions.json"))


def carried_out(moves, way, delay):
    """What the arms do in a trial when the policy knows the script but answers late; and the steps at which it looked."""
    schedule, plans, step, coming, looks, done = Schedule(0, **late.options(way, delay)), Plans(late.REST), 0, None, [], []
    while True:
        if coming is not None and step == coming+delay:
            part, first = schedule.plan(coming, step, 100)
            behind = coming-looks.index(coming)*delay if way == "wait" else max(0, coming-delay)       # where the script stands at that look
            plans.add(step if first is None else first, moves[np.minimum(np.arange(behind, behind+100), STEPS-1)][part], step)
            coming = None
        if coming is None and schedule.next is not None and step >= schedule.next:
            coming = step
            looks.append(step)
            continue
        if coming is None and schedule.next is None and step >= plans.found[-1][0]+len(plans.found[-1][1])+late.HOLD:
            return np.array(done), np.array(looks)
        done.append(plans.at(step)[0])
        step += 1


def archive(folder):
    """An archive like that of ros2/study/run.py, with two trials of each kind."""
    cell, folder = Cell(), Path(folder)
    for part in ("same", "late/standard-0", "live/ahead-0"):
        (folder/part).mkdir(parents=True)
    def tried(cubes, actions):
        stages, ends = zip(*((replay(cell, c, a), cell.cube.copy()) for c, a in zip(cubes, actions)))
        return np.array(stages, np.int8), np.array(ends)
    cubes = np.array(OLD["dev"][:2])
    actions = np.array([demos.script(cell.model, c)[0] for c in cubes])
    stages, ends = tried(cubes, actions)
    np.savez(folder/"direct.npz", cubes=cubes, actions=actions, stages=stages)
    for i in range(2):
        np.savez(folder/"same"/f"dev-{i:03d}.npz", cube=cubes[i], actions=actions[i], stages=stages[i], end=ends[i])
    (folder/"same.json").write_text(json.dumps(dict(trials=2, numbers=actions.size, numbers_that_differ=0, stages_that_differ=0)))
    (folder/"machine.json").write_text("{}")
    cubes = np.array(NEW["test"][:2])
    moves = [demos.script(cell.model, c)[0] for c in cubes]
    for way, delay in score.CASES:
        actions, looks = zip(*(carried_out(m, way, delay) for m in moves))
        stages, ends = tried(cubes, actions)
        np.savez(folder/"late"/"standard-0"/f"{way}-{delay}-000.npz", cubes=cubes, actions=np.array(actions), stages=stages, ends=ends, looks=looks[0])
    with (folder/"live"/"ahead-0"/"looks.csv").open("w", newline="") as f:
        for i in range(2):                                          # a look at step 0 and another at step 75, answers after 130 and 150 ms
            actions = np.concatenate([np.repeat(late.REST[None], 9, 0), moves[i]])
            stages, ends = tried(cubes[i:i+1], [actions])
            when, plan = 10**9*(1+i)+np.arange(len(actions))*20*10**6, np.full(len(actions), -1)
            plan[9:85], plan[85:] = 1, 2
            np.savez(folder/"live"/"ahead-0"/f"test-{i:03d}.npz", cube=cubes[i], actions=actions, stages=stages[0], end=ends[0], when=when, plan=plan, start=1)
            for step, ms in ((0, 130), (75, 150)):
                came = when[step]+15*10**6
                csv.writer(f).writerow([f"test-{i:03d}", 1+step, 0, 100, -1, came, came+10**6, came+(1+ms)*10**6, came+(2+ms)*10**6])
    return folder


def pack(folder, file, spoilt=None):
    names = sorted(f.relative_to(folder).as_posix() for f in folder.rglob("*") if f.is_file())
    with zipfile.ZipFile(file, "w") as z:
        for name in names:
            z.writestr(name, (folder/name).read_bytes()+(b" " if name == spoilt else b""))
        z.writestr("manifest.json", json.dumps({n: hashlib.sha256((folder/n).read_bytes()).hexdigest() for n in names}))
    return file


class ArchiveTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.place = tempfile.TemporaryDirectory()
        cls.folder = archive(Path(cls.place.name)/"out")
        cls.theirs = score.main(cls.folder)

    @classmethod
    def tearDownClass(cls):
        cls.place.cleanup()

    def look(self, **options):
        with mock.patch("builtins.print"):
            return check_ros2.main(pack(self.folder, Path(self.place.name)/"a.zip", **options))

    def test_it_agrees_with_the_records_and_notices_a_change(self):
        found = self.look()
        self.assertEqual((found["files_changed"], found["trials_that_differ"], found["trials_with_another_outcome"]), ([], [], []))
        self.assertEqual((found["trials_played_again"], found["cubes_that_end_more_than_1_mm_away"]), (2+10*2+2, 0))
        self.assertEqual({k: v["percent"] for k, v in found["late"].items()}, {k: v["success"]["percent"] for k, v in self.theirs["late"].items()})
        self.assertEqual({k: v["percent"] for k, v in found["late_held"].items()}, {k: v["held"]["percent"] for k, v in self.theirs["late"].items()})
        self.assertEqual({found["late"][k]["percent"] for k in ("none 0", "wait 25", "ahead 25")}, {100})
        real = found["real_time"]["ahead-0"]
        self.assertEqual((real["steps_per_second"], real["step_ms"][3], real["thinking_ms"][0]), (50, 20, 140))
        self.assertEqual((real["looks"], real["picture_ms"][0], real["picture_to_action_ms"][3]), (4, 15, 200))        # ten steps after the second look

        file = self.folder/"late"/"standard-0"/"ahead-25-000.npz"
        good = file.read_bytes()
        with np.load(file) as f:
            record = {k: f[k] for k in f.files}
        try:
            record["stages"][1, 380:] = 0                                      # a record that is not what happens
            np.savez(file, **record)
            found = self.look(spoilt="direct.npz")                             # and a file that was changed later
            self.assertEqual(found["files_changed"], ["direct.npz"])
            self.assertEqual(found["trials_that_differ"], ["standard-0 ahead 25 1"])
            self.assertEqual(found["trials_with_another_outcome"], ["standard-0 ahead 25 1"])
            record["looks"] = record["looks"]+1                                # not the delay that was announced
            np.savez(file, **record)
            with self.assertRaises(SystemExit):
                self.look()
        finally:
            file.write_bytes(good)

    def test_tables(self):
        with mock.patch("builtins.print"):
            tables_ros2.main(pack(self.folder, Path(self.place.name)/"b.zip"), Path(self.place.name)/"tables")
        with (Path(self.place.name)/"tables"/"trials.csv").open(newline="") as f:
            trials = list(csv.DictReader(f))
        with (Path(self.place.name)/"tables"/"looks.csv").open(newline="") as f:
            looks = list(csv.DictReader(f))
        self.assertEqual(len(trials), 24)
        self.assertEqual([(r["test"], r["way"], r["delay_s"], r["position"]) for r in trials[2:3]+trials[-1:]],
                         [("fixed delay", "none", "0.0", "test-000"), ("real time through ROS 2", "ahead", "", "test-001")])
        self.assertEqual([tuple(r.values()) for r in looks[:2]], [("ahead-0", "test-000", "0", "15.0", "130.0", "180.0"), ("ahead-0", "test-000", "75", "15.0", "150.0", "200.0")])


class JoinsTest(unittest.TestCase):
    def test_a_plan_that_is_behind(self):
        actions, stages = np.zeros((60, 14), int), np.zeros(60, np.int8)
        actions[20:40, 13], actions[47:, 13] = 9000, 9000                      # the old plan opens the right hand at 20, the new one at 47
        actions[40:, 1], actions[30:, 8] = 2000, 100
        stages[5:25], stages[25:42] = 2, 4                                     # the left hand loses the cube two steps after the take-over
        found = joins_ros2.trial(actions, stages, [10, 40])
        self.assertAlmostEqual(found["left"], np.degrees(.2))
        self.assertEqual((found["right"], found["jumps"][0]), (0, 0))
        self.assertEqual((found["won"], found["held"], found["lost"], found["there"]), (True, False, 42, True))
        self.assertEqual((found["apart"], found["behind"]), (True, 27))
        table = joins_ros2.summary([found, joins_ros2.trial(actions*0, stages*0+4, [10, 40])])
        self.assertEqual((table["lost"], table["at_the_last_take_over"]["trials"], table["held"]["apart"], table["failed"]["all"]), (1, 1, 0, 0))

    def test_a_cube_that_is_dropped(self):
        actions, stages = np.zeros((60, 14), int), np.zeros(60, np.int8)
        for end, soon in ((13, True), (20, True), (21, False), (45, True), (9, False)):
            stages[:], stages[5:end] = 0, 2
            found = joins_ros2.trial(actions, stages, [10, 40])
            self.assertEqual((found["won"], found["best"], found["soon"]), (False, 2, soon), end)
        failed = joins_ros2.summary([found, joins_ros2.trial(actions, stages*0+1, [40]), joins_ros2.trial(actions, stages*0, [40])])["failed"]
        self.assertEqual(failed, dict(all=3, never_touched=1, touched=1, dropped=1, soon=0))


@unittest.skipUnless((RESULTS/"trials.csv").exists(), "no results yet")
class CommittedTest(unittest.TestCase):
    """The committed tables agree with each other, and the figure can be drawn from them."""

    @classmethod
    def setUpClass(cls):
        cls.results = json.loads((RESULTS/"results.json").read_text())
        cls.trials, cls.looks = [], []
        for rows, name in ((cls.trials, "trials.csv"), (cls.looks, "looks.csv")):
            with (RESULTS/name).open(newline="") as f:
                rows.extend(csv.DictReader(f))

    def rates(self, rows, stored):
        for column, which in (("success", "success"), ("held_at_the_end", "held")):
            self.assertAlmostEqual(100*np.mean([int(r[column]) for r in rows]), stored[which]["percent"], delta=.006)

    def test_rates_follow_from_the_trials(self):
        self.assertEqual(len(self.trials), 100+10*1500+400)
        for case, stored in self.results["late"].items():
            way, delay = case.split()
            mine = [r for r in self.trials if r["test"] == "fixed delay" and r["way"] == way and round(50*float(r["delay_s"])) == int(delay)]
            self.assertEqual(len(mine), 1500)
            self.rates(mine, stored)
        for way, stored in self.results["live"].items():
            mine = [r for r in self.trials if r["test"].startswith("real time") and r["way"] == way]
            self.assertEqual(len(mine), stored["trials"])
            self.rates(mine, stored)
            self.assertAlmostEqual(np.median([float(r["handed_over_s"]) for r in mine if r["success"] == "1"]), stored["median_seconds_until_handed_over"], delta=.011)

    def test_the_positions_are_those_of_the_plan(self):
        for r in self.trials:
            part, k = r["position"].split("-")
            x, y = (NEW if part == "test" else OLD)[part][int(k)]
            self.assertLess(abs(float(r["x"])-x)+abs(float(r["y"])-y), 2e-4)

    def test_delays_follow_from_the_looks(self):
        for run, stored in self.results["times"].items():
            mine = [r for r in self.looks if r["run"] == run]
            for column, which in (("picture_ms", "picture"), ("network_ms", "thinking"), ("picture_to_action_ms", "whole")):
                values = [float(r[column]) for r in mine]
                self.assertEqual(len(values), stored[which]["n"])
                self.assertAlmostEqual(np.median(values), stored[which]["p50"], delta=.11)
                self.assertAlmostEqual(max(values), stored[which]["max"], delta=.051)

    def test_failures_follow_from_the_trials(self):
        found = json.loads((RESULTS/"joins.json").read_text())
        for case, stored in [*self.results["late"].items(), ("real time", self.results["live"]["ahead"])]:
            mine, n = found[case], found[case]["trials"]
            self.assertAlmostEqual(100*(1-mine["failed"]["all"]/n), stored["success"]["percent"], delta=.006)
            self.assertAlmostEqual(100*mine["held"]["trials"]/n, stored["held"]["percent"], delta=.006)
            self.assertEqual(mine["held"]["trials"]+mine["lost"]+mine["failed"]["all"], n)
            self.assertEqual(sum(mine["failed"][k] for k in ("never_touched", "touched", "dropped")), mine["failed"]["all"])

    @unittest.skipUnless((RESULTS/"check.json").exists(), "not looked at yet")
    def test_the_second_look_agrees(self):
        found = json.loads((RESULTS/"check.json").read_text())
        self.assertTrue(found["same_verdicts"])
        self.assertEqual((found["files_changed"], found["trials_played_again"]), ([], 15500))
        for case, stored in self.results["late"].items():
            self.assertAlmostEqual(found["late"][case]["percent"], stored["success"]["percent"], delta=.2)
            self.assertAlmostEqual(found["late_held"][case]["percent"], stored["held"]["percent"], delta=.2)

    def test_figure(self):
        try:
            from report import plot_ros2
        except ImportError:
            self.skipTest("needs matplotlib")
        with tempfile.TemporaryDirectory() as d:
            plot_ros2.main(Path(d)/"a.png")
            self.assertGreater((Path(d)/"a.png").stat().st_size, 50000)


if __name__ == "__main__":
    unittest.main()
