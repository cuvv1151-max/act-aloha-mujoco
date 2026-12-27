"""The two arms as a ROS 2 robot: MuJoCo behind the topics that the driver of a real robot has.

    publishes   /joint_states           sensor_msgs/JointState            the 16 joints after every step of 20 ms, and between trials
                /cube                   geometry_msgs/PoseStamped         when a picture is due; only a simulator knows this
                /episode                std_msgs/Header                   a trial begins: its first moment and its name
                /outcome                diagnostic_msgs/DiagnosticStatus  a trial is over
                /clock                  rosgraph_msgs/Clock
    subscribes  /arms/joint_trajectory  trajectory_msgs/JointTrajectory   see wire.py
    service     /reset                  std_srvs/Trigger                  arms to the start, the cube to the parameter cube

realtime: a step every 20 ms, whatever the policy does, as on a real robot. Without a new trajectory the arms hold still.
Otherwise time stands still while the arms have nothing to do. Then a trial does not depend on the speed of the computer.
"""
import sys
import threading
from pathlib import Path
from time import perf_counter, perf_counter_ns, sleep

import numpy as np
import rclpy
from diagnostic_msgs.msg import DiagnosticStatus, KeyValue
from geometry_msgs.msg import PoseStamped
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile
from rosgraph_msgs.msg import Clock
from sensor_msgs.msg import JointState
from std_msgs.msg import Header
from std_srvs.srv import Trigger
from trajectory_msgs.msg import JointTrajectory

from act.cell import FPS, OPEN, SHUT, STAGES, START, Cell, whole

from . import wire
from .parent import leave_with_parent
from .plans import Plans

LATCHED = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)      # who joins late still gets the last ones
REST = whole(np.array([*START[:6], (START[6]-SHUT)/(OPEN-SHUT)]*2))            # the start pose as an action


class Robot(Node):
    def __init__(self):
        super().__init__("robot")
        for name, value in dict(cube=[.1, .5], episode="", length=600, realtime=True, camera_every=2, log="").items():
            self.declare_parameter(name, value)
        self.realtime = self.get_parameter("realtime").value
        self.cell, self.plans, self.turn = Cell(), Plans(REST), threading.Condition()
        self.cell.reset(self.get_parameter("cube").value)
        self.step, self.start, self.length, self.running, self.over, self.due = 1, 1, 0, False, False, 0.      # no moment has the stamp 0: it means now
        self.joints = self.create_publisher(JointState, "joint_states", 200)
        self.cube = self.create_publisher(PoseStamped, "cube", 1)
        self.episode = self.create_publisher(Header, "episode", LATCHED)
        self.outcome = self.create_publisher(DiagnosticStatus, "outcome", LATCHED)
        self.clock = self.create_publisher(Clock, "clock", 10)
        self.create_subscription(JointTrajectory, "arms/joint_trajectory", self.follow, 10)
        self.create_service(Trigger, "reset", self.reset)
        self.loop = threading.Thread(target=self.live)
        self.loop.start()

    # ------------------------------------------------------------ messages

    def reset(self, request, response):
        with self.turn:
            cube, self.name = self.get_parameter("cube").value, self.get_parameter("episode").value
            self.length, self.log = self.get_parameter("length").value, self.get_parameter("log").value
            self.at = tuple(cube)
            self.cell.reset(self.at)
            self.plans.clear()
            self.step += 1                                          # nothing that was seen before belongs to this trial
            self.start, self.running = self.step, True
            self.record = dict(actions=np.empty((self.length, 14), np.int16), stages=np.empty(self.length, np.int8),
                               plan=np.empty(self.length, np.int64), when=np.empty(self.length, np.int64))
            self.episode.publish(Header(stamp=wire.stamp(self.step), frame_id=self.name))
            self.tell(True)
            self.due = perf_counter()
            self.turn.notify_all()
        response.success, response.message = True, self.name
        return response

    def follow(self, message):
        try:
            actions = wire.actions_of(message)
        except ValueError as problem:
            self.get_logger().warning(f"Trajectory refused: {problem}")
            return
        with self.turn:
            if not self.running or message.header.frame_id != self.name:
                self.get_logger().info(f"Trajectory for {message.header.frame_id or 'no trial'} came after its end", once=True)
                return
            first = wire.step_of(message.header.stamp) or self.step
            if not self.plans.add(first, actions, self.step):
                self.get_logger().warning("Trajectory refused: all of its points have gone by")
            self.turn.notify_all()

    def tell(self, look):
        self.joints.publish(wire.joint_state(self.step, self.cell.data.qpos[:16]))
        self.clock.publish(Clock(clock=wire.stamp(self.step)))
        if look:
            pose, (x, y, z, w, i, j, k) = PoseStamped(), self.cell.data.qpos[16:23].tolist()
            pose.header.stamp, pose.header.frame_id = wire.stamp(self.step), "world"
            pose.pose.position.x, pose.pose.position.y, pose.pose.position.z = x, y, z
            pose.pose.orientation.w, pose.pose.orientation.x, pose.pose.orientation.y, pose.pose.orientation.z = w, i, j, k
            self.cube.publish(pose)

    # ------------------------------------------------------------ the loop

    def live(self):
        """The loop that moves the arms. Messages only change what it will do next."""
        every = self.get_parameter("camera_every").value
        while not self.over:
            with self.turn:
                if not self.running:
                    if not self.turn.wait(.2):
                        self.tell(True)                             # as the driver of a real robot, also when there is nothing to do
                    continue
                if not self.realtime and self.plans.finished(self.step):
                    if self.turn.wait(1.) is False and self.running and self.plans.finished(self.step):
                        self.tell(True)                             # nobody answered: show the same moment again
                    continue
                self.advance()
                start = self.start
                if not self.realtime:
                    self.arrive(self.plans.finished(self.step))
            if self.realtime:
                self.due += 1/FPS
                late = perf_counter()-self.due
                if late > 1/FPS:                                    # more than a step behind: go on from here, do not hurry
                    self.due += late
                elif late < 0:
                    sleep(-late)
                with self.turn:                                     # where the arms are after 20 ms can be seen after 20 ms, not before
                    if self.running and self.start == start:        # no new trial meanwhile
                        self.arrive((self.step-start) % every == 0)

    def advance(self):
        k = self.step-self.start
        action, first = self.plans.at(self.step)
        self.record["when"][k], self.record["actions"][k], self.record["plan"][k] = perf_counter_ns(), action, max(-1, first-self.start)
        self.record["stages"][k] = self.cell.step(action)
        self.step += 1

    def arrive(self, look):
        """The arms have made a step."""
        done = self.step-self.start == self.length
        self.tell(look and not done)
        if done:
            self.finish()

    def finish(self):
        self.running = False
        stages = self.record["stages"]
        if self.log:
            path = Path(self.log)/f"{self.name}.npz"
            path.parent.mkdir(parents=True, exist_ok=True)
            part = path.with_suffix(".part.npz")
            np.savez_compressed(part, cube=self.at, end=self.cell.cube, start=self.start, **self.record)
            part.replace(path)
        best, last = int(stages.max()), int(stages[-1])
        values = dict(best_stage=best, last_stage=last, handed_over_at_step=int((stages == 4).argmax()) if best == 4 else -1)
        self.outcome.publish(DiagnosticStatus(level=DiagnosticStatus.OK if best == 4 else DiagnosticStatus.WARN, name=self.name, message=STAGES[best],
                                              hardware_id="simulation", values=[KeyValue(key=k, value=str(v)) for k, v in values.items()]))

    def stop(self):
        with self.turn:
            self.over = True
            self.turn.notify_all()
        self.loop.join()


def main():
    leave_with_parent()
    sys.setswitchinterval(5e-4)                                     # a message may hold the loop up for half a millisecond, not for five
    rclpy.init()
    robot = Robot()
    try:
        rclpy.spin(robot)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        robot.stop()
        robot.destroy_node()
        rclpy.try_shutdown()
