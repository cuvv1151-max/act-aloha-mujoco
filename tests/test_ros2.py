"""The logic of the ROS 2 nodes, without ROS."""
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

import ros2.study  # noqa: F401 - makes the two modules below importable
from act import demos
from act.cell import STEPS, Cell
from act_policy.schedule import Schedule
from aloha_sim.plans import Plans
from ros2.study import late, lock, score

from .tools import draws


class PlansTest(unittest.TestCase):
    def test_rest_then_plan_then_hold(self):
        plans = Plans("rest")
        self.assertEqual(plans.at(5), ("rest", -1))
        self.assertTrue(plans.finished(5))
        self.assertTrue(plans.add(10, "abc", 6))
        self.assertEqual([plans.at(s)[0] for s in (9, 10, 11, 12, 13, 50)], ["rest", "a", "b", "c", "c", "c"])
        self.assertEqual([plans.finished(s) for s in (12, 13)], [False, True])

    def test_steps_that_have_gone_by_are_left_out(self):
        plans = Plans("rest")
        plans.add(0, "abcdef", 0)
        plans.add(3, "DEFGHI", 5)                                              # belongs to step 3, comes at step 5
        self.assertEqual("".join(plans.at(s)[0] for s in range(5, 9)), "FGHI")
        self.assertFalse(plans.add(0, "abcde", 9))                             # nothing is left of this one
        self.assertEqual(plans.at(9), ("I", 3))

    def test_the_old_plan_goes_on_until_the_new_one_begins(self):
        plans = Plans("rest")
        plans.add(0, "abcdef", 0)
        plans.add(4, "XYZ", 2)
        self.assertEqual("".join(plans.at(s)[0] for s in range(2, 7)), "cdXYZ")
        plans.clear()
        self.assertEqual(plans.at(5), ("rest", -1))


class ScheduleTest(unittest.TestCase):
    def follow(self, lead, stamped, late, total=400):
        """The step of the task that the arms carry out at every step of a trial."""
        schedule, plans, step, coming, done = Schedule(0, lead, stamped, total), Plans(None), 0, None, []
        while schedule.next is not None or coming or not plans.finished(step):
            if coming and step == coming[0]+late:
                seen, coming = coming[0], None
                before = max((d for d in done[:seen] if d is not None), default=-1)+1
                task = done[seen] if seen < len(done) and done[seen] is not None else before       # what a perfect policy sees there
                part, first = schedule.plan(seen, step, 100)
                plans.add(step if first is None else first, list(range(task, task+100))[part], step)
            if not coming and schedule.next is not None and step >= schedule.next:
                coming = (step,)
                if late == 0:
                    continue
            action, _ = plans.at(step)
            done.append(None if plans.finished(step) else action)
            step += 1
        return done

    def test_no_delay(self):
        for lead in (0, 25):
            self.assertEqual(self.follow(lead, True, 0), list(range(400)))

    def test_wait(self):
        done = self.follow(0, True, 7)
        self.assertEqual(len(done), 400+4*7)
        self.assertEqual([d for d in done if d is not None], list(range(400)))

    def test_ahead(self):
        for late in (1, 10, 25):                                               # no step twice, none left out, one pause at the start
            done = self.follow(25, True, late)
            self.assertEqual(done, [None]*late+list(range(400)))

    def test_ahead_when_the_answer_takes_longer_than_planned(self):
        done = self.follow(25, True, 40)
        self.assertEqual([d for d in done if d is not None], list(range(400)))
        pauses = [i for i, d in enumerate(done) if d is None]
        self.assertEqual(len(pauses), 40+15*4)                                 # 15 steps of standing still after each plan but the last

    def test_which_part_is_sent(self):
        schedule = Schedule(1000, 25, True, 400)
        self.assertEqual(schedule.plan(1000, 1012, 100), (slice(0, 100), None))      # the arms have not moved yet: all of it, now
        self.assertEqual((schedule.first, schedule.next), (1012, 1087))
        self.assertEqual(schedule.plan(1087, 1099, 100), (slice(0, 100), 1087))      # they still move: all of it, with its time
        self.assertEqual((schedule.first, schedule.next), (1087, 1162))
        self.assertEqual(schedule.plan(1162, 1200, 100), (slice(25, 100), None))     # they have stood still since 1187: the rest, now
        self.assertEqual((schedule.first, schedule.next), (1175, 1250))
        self.assertEqual(schedule.plan(1250, 1262, 100), (slice(0, 100), 1250))
        self.assertEqual(schedule.plan(schedule.next, schedule.next+12, 100), (slice(0, 100), 1325))
        self.assertIsNone(schedule.next)                                       # 0-75-150-225-300-400
        schedule = Schedule(0, 25, False, 400)
        schedule.plan(0, 10, 100)
        self.assertEqual(schedule.plan(85, 100, 100), (slice(0, 100), None))         # the mistake: from its first step

    def test_rewind_repeats_what_was_done(self):
        done = self.follow(25, False, 25)
        self.assertEqual(done[25:125], list(range(100)))
        self.assertEqual(done[125:128], [75, 76, 77])                          # back by 25 steps
        self.assertEqual(done[-1], 399)


class LateTest(unittest.TestCase):
    @draws
    def test_a_perfect_policy_hands_over_in_time(self):
        """A policy that knows the script: late answers do no harm unless the robot starts them from the beginning."""
        import torch
        cube = (.1, .5)
        moves = demos.script(Cell().model, cube)[0]

        class Script(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.at, self.steps = torch.nn.Parameter(torch.zeros(1)), []

            def act(self, image, joints):
                step = self.steps.pop(0)
                rows = np.concatenate([moves[step:step+100], np.repeat(moves[-1:], max(0, step+100-STEPS), 0)])
                return torch.tensor(rows*1e-4)[None]

        with late.crew(1, (60, 80, 256)) as pool:
            for way, delay, steps, length in (("none", 0, (0, 100, 200, 300), 450), ("ahead", 25, (0, 75, 150, 225, 300), 475), ("wait", 25, (0, 100, 200, 300), 550),
                                              ("ahead", 50, (0, 50, 100, 150, 200, 250, 300), 500)):
                model = Script()
                model.steps = list(steps)
                found = late.rollout(model, [cube], way, delay, pool)
                self.assertEqual(found["stages"].shape, (1, length))
                self.assertEqual(found["stages"][0, -1], 4, (way, delay))
                self.assertEqual(model.steps, [])

    def test_verdicts_from_known_records(self):
        """Made-up records whose tables can be worked out by hand."""
        share = {"none": .96, "wait": .96, "ahead": .95, "rewind": .80}
        with tempfile.TemporaryDirectory() as folder:
            out = Path(folder)
            (out/"same.json").write_text('{"trials": 100, "numbers": 560000, "numbers_that_differ": 0, "stages_that_differ": 0}')
            for seed in range(3):
                (out/"late"/f"standard-{seed}").mkdir(parents=True)
                for way, delay in score.CASES:
                    for k in range(0, 500, 100):
                        stages = np.zeros((100, 450), np.int8)
                        stages[:round(100*share[way]), 300:] = 4
                        stages[0, 400:] = 2                                    # lets go of it later on
                        np.savez(out/"late"/f"standard-{seed}"/f"{way}-{delay}-{k:03d}.npz", cubes=np.zeros((100, 2)), stages=stages)
            for name, places in (("ahead-0", 100), ("ahead-1", 100), ("ahead-2", 100), ("wait-0", 10)):
                (out/"live"/name).mkdir(parents=True)
                with (out/"live"/name/"looks.csv").open("w") as f:
                    for i in range(places):
                        when, plan = 10**9*i+np.arange(450)*20*10**6, np.full(450, -1)
                        plan[12:87], plan[87:] = 0, 87
                        stages = np.where(np.arange(450) >= 350, 4 if i % 25 else 1, 0)
                        np.savez(out/"live"/name/f"test-{i:03d}.npz", stages=stages, when=when, plan=plan, start=1000*i+1)
                        for look in (0, 70):                                   # picture 30 ms after the step, 150 ms of thinking
                            seen = when[look]
                            print(f"test-{i:03d}", 1000*i+1+look, 0, 100, -1, seen+30*10**6, seen+31*10**6, seen+181*10**6, seen+182*10**6, sep=",", file=f)
            found = score.main(out)
        self.assertEqual(found["late"]["ahead 25"]["success"]["percent"], 95)
        self.assertEqual(found["late"]["ahead 25"]["held"]["percent"], 94)
        self.assertEqual(found["live"]["ahead"]["success"]["percent"], 96)
        self.assertEqual((found["live"]["ahead"]["trials"], found["live"]["ahead"]["steps_per_second"], found["live"]["ahead"]["median_seconds_until_handed_over"]), (300, 50., 7.))
        t = found["times"]["ahead-1"]
        self.assertEqual((t["from_step_to_step"]["p50"], t["percent_over_25_ms"], t["picture"]["max"], t["thinking"]["p50"]), (20., 0., 30., 150.))
        self.assertEqual((t["whole"]["max"], t["whole"]["n"]), (340., 200))    # 17 steps after the second look
        self.assertEqual([v["holds"] for v in found["verdicts"].values()], [True]*4)
        self.assertLess(found["verdicts"]["2a thinking ahead costs less than 5 points at 0.5 s"]["interval"][0], -1)

    def test_lock_covers_the_nodes(self):
        names = lock.files()
        for name in ("ros2/src/aloha_sim/aloha_sim/robot.py", "ros2/src/act_policy/act_policy/schedule.py", "ros2/src/act_bringup/launch/handover.launch.py",
                     "ros2/study/positions.json", "ros2/study/score.py"):
            self.assertIn(name, names)
        if lock.STORE.exists():
            self.assertEqual(lock.check(), [])

    def test_positions_are_new(self):
        old = json.loads(Path(lock.ROOT/"results"/"positions.json").read_text())
        new = json.loads(Path(lock.HERE/"positions.json").read_text())["test"]
        taken = {tuple(p) for part in old.values() for p in part}
        self.assertEqual(len({tuple(p) for p in new}), 500)
        self.assertFalse(taken & {tuple(p) for p in new})
        self.assertTrue(all(0 <= x <= .2 and .4 <= y <= .6 for x, y in new))


if __name__ == "__main__":
    unittest.main()
