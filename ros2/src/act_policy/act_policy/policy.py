"""ACT as a ROS 2 node: it looks once, plans 100 steps, and looks again when the plan runs out.

    subscribes  /top/image_raw          sensor_msgs/Image
                /joint_states           sensor_msgs/JointState
                /episode                std_msgs/Header
    publishes   /arms/joint_trajectory  trajectory_msgs/JointTrajectory
    service     /policy/ready           std_srvs/Trigger            whether pictures and joints arrive and somebody listens

A real robot does not wait while the network computes. Two parameters say what happens then:

    lead     how many steps before the end of its plan the policy looks again. 0: only when the plan is finished, and
             the arms hold still until the next one comes.
    stamped  the time stamp of the new plan says which moment it belongs to, and the robot leaves out the steps that the
             arms have made since the look. If they have come to a stop meanwhile, the policy leaves these steps out
             itself, because time went on and the arms did not. Without stamped the robot starts the plan from its first
             step, although the arms have moved on: a mistake that is easy to make, because a time stamp of 0 means now.
"""
import threading
from pathlib import Path
from time import perf_counter_ns

import numpy as np
import rclpy
import torch
from aloha_sim import wire
from aloha_sim.parent import leave_with_parent
from message_filters import Subscriber, TimeSynchronizer
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile
from sensor_msgs.msg import Image, JointState
from std_msgs.msg import Header
from std_srvs.srv import Trigger
from trajectory_msgs.msg import JointTrajectory

from act.cell import STEPS, whole
from act.train import load

from .schedule import Schedule


class Policy(Node):
    def __init__(self):
        super().__init__("policy")
        for name, value in dict(weights="", lead=0, stamped=True, threads=0, log="").items():
            self.declare_parameter(name, value)
        self.lead, self.stamped, threads, log = (self.get_parameter(n).value for n in ("lead", "stamped", "threads", "log"))
        if threads:
            torch.set_num_threads(threads)
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.model = load(self.get_parameter("weights").value, self.device)
        c = self.model.config
        for _ in range(3):                                          # the first passes are slow: before anybody waits for them
            self.think(np.zeros((c.height, c.image_width, 3), np.uint8), np.zeros(14))
        self.turn, self.schedule, self.episode, self.seen, self.now, self.over = threading.Condition(), None, None, None, 0, False
        self.table = None
        if log:
            Path(log).mkdir(parents=True, exist_ok=True)
            self.table = (Path(log)/"looks.csv").open("a", buffering=1)
        self.create_subscription(JointState, "joint_states", self.tick, 1)
        self.create_subscription(Header, "episode", self.begin, QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL))
        both = Subscriber(self, Image, "top/image_raw", qos_profile=1), Subscriber(self, JointState, "joint_states", qos_profile=200)
        self.together = TimeSynchronizer(both, 200)
        self.together.registerCallback(self.look)
        self.out = self.create_publisher(JointTrajectory, "arms/joint_trajectory", 10)
        self.create_service(Trigger, "policy/ready", self.ready)
        self.loop = threading.Thread(target=self.live)
        self.loop.start()
        self.get_logger().info(f"Ready on {self.device} with {torch.get_num_threads()} threads")

    # ------------------------------------------------------------ messages

    def ready(self, request, response):
        response.success = self.seen is not None and self.out.get_subscription_count() > 0
        return response

    def begin(self, message):
        with self.turn:
            self.episode, self.schedule = message.frame_id, Schedule(wire.step_of(message.stamp), self.lead, self.stamped, STEPS)
            self.turn.notify_all()

    def tick(self, message):
        self.now = wire.step_of(message.header.stamp)

    def look(self, image, joints):
        with self.turn:
            self.seen = wire.step_of(image.header.stamp), wire.pixels(image), wire.observation(joints), perf_counter_ns()
            self.turn.notify_all()

    # ------------------------------------------------------------ the loop

    def think(self, image, joints):
        image = torch.from_numpy(np.array(image)[None]).to(self.device)
        joints = torch.from_numpy(joints[None]).float().to(self.device)
        return whole(self.model.act(image, joints)[0].cpu().numpy())

    def live(self):
        while True:
            with self.turn:
                while not self.over and not (self.schedule and self.seen and self.schedule.next is not None and self.seen[0] >= self.schedule.next):
                    self.turn.wait(.2)
                if self.over:
                    return
                episode, schedule, (step, image, joints, came) = self.episode, self.schedule, self.seen
            began = perf_counter_ns()
            actions = self.think(image, joints)
            ended = perf_counter_ns()
            with self.turn:
                if schedule is not self.schedule:                   # another trial has begun meanwhile
                    continue
                part, first = schedule.plan(step, max(self.now, step), len(actions))
            self.out.publish(wire.trajectory(actions[part], episode, first))
            if self.table:
                print(episode, step, part.start, part.stop, -1 if first is None else first, came, began, ended, perf_counter_ns(), sep=",", file=self.table)

    def stop(self):
        with self.turn:
            self.over = True
            self.turn.notify_all()
        self.loop.join()


def main():
    leave_with_parent()
    rclpy.init()
    policy = Policy()
    try:
        rclpy.spin(policy)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        policy.stop()
        policy.destroy_node()
        rclpy.try_shutdown()
