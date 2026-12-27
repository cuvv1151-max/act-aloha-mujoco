"""One trial after another: put the cube somewhere, start, wait for the outcome.

    calls       /robot/set_parameters  rcl_interfaces/SetParameters      where the cube goes and the name of the trial
                /policy/ready          std_srvs/Trigger                   before the first trial: is everybody connected?
                /reset                 std_srvs/Trigger
    subscribes  /outcome               diagnostic_msgs/DiagnosticStatus

Trials whose record is already in the folder log are left out, so the same command goes on after an interruption.
The node ends after the last trial, and the launch file ends with it.
"""
import json
import sys
from pathlib import Path
from time import monotonic

import rclpy
from aloha_sim.parent import leave_with_parent
from diagnostic_msgs.msg import DiagnosticStatus
from rcl_interfaces.srv import SetParameters
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from rclpy.parameter import Parameter
from rclpy.qos import DurabilityPolicy, QoSProfile
from std_srvs.srv import Trigger


class Trials(Node):
    def __init__(self):
        super().__init__("trials")
        for name, value in dict(positions="", part="", begin=0, count=0, cube=[.1, .5], log="", patience=90.).items():
            self.declare_parameter(name, value)
        get = lambda name: self.get_parameter(name).value
        self.log, self.patience, self.ended = get("log"), get("patience"), {}
        if get("positions"):
            places = json.loads(Path(get("positions")).read_text())[get("part")]
            chosen = range(get("begin"), min(len(places), get("begin")+(get("count") or len(places))))
            self.jobs = [(f"{get('part')}-{i:03d}", places[i]) for i in chosen]
        else:
            self.jobs = [(f"demo-{i:03d}", list(get("cube"))) for i in range(max(1, get("count")))]
        self.create_subscription(DiagnosticStatus, "outcome", lambda m: self.ended.__setitem__(m.name, m), QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL))
        self.where, self.able, self.reset = self.create_client(SetParameters, "robot/set_parameters"), self.create_client(Trigger, "policy/ready"), self.create_client(Trigger, "reset")

    def until(self, true, seconds):
        end = monotonic()+seconds
        while rclpy.ok() and not true() and monotonic() < end:
            rclpy.spin_once(self, timeout_sec=.1)
        return true()

    def ask(self, client, request):
        answer = client.call_async(request)
        if not self.until(answer.done, 10):
            raise RuntimeError(f"no answer from {client.srv_name}")
        return answer.result()

    def ready(self):
        """The robot serves and the policy sees through the camera. Nodes that have started do not hear each other at once."""
        return all(client.service_is_ready() for client in (self.where, self.able, self.reset)) and self.ask(self.able, Trigger.Request()).success

    def recorded(self, name):
        return bool(self.log) and (Path(self.log)/f"{name}.npz").exists()

    def run(self):
        if not self.until(self.ready, 180):
            raise RuntimeError("robot, camera or policy did not start within three minutes")
        todo = [j for j in self.jobs if not self.recorded(j[0])]
        won = 0
        for k, (name, cube) in enumerate(todo, 1):
            for attempt in range(3):
                found = self.ask(self.where, SetParameters.Request(parameters=[Parameter("cube", value=[float(v) for v in cube]).to_parameter_msg(),
                                                                               Parameter("episode", value=name).to_parameter_msg()]))
                if not all(r.successful for r in found.results):
                    raise RuntimeError(f"the robot refused {name}: {found.results}")
                self.ask(self.reset, Trigger.Request())
                if self.until(lambda: name in self.ended, self.patience) or self.recorded(name):       # a trial that has a record is never repeated
                    break
                self.get_logger().warning(f"{name}: no outcome after {self.patience:.0f} s, once more")
            else:
                raise RuntimeError(f"{name} did not end three times")
            m = self.ended.pop(name, None) or DiagnosticStatus(level=DiagnosticStatus.STALE, message="recorded, but its outcome did not arrive")
            won += m.level == DiagnosticStatus.OK
            self.get_logger().info(f"{name}: {m.message}   ({won} of {k} succeeded, {len(todo)-k} to go)")


def main():
    leave_with_parent()
    rclpy.init()
    trials, code = Trials(), 1
    try:
        trials.run()
        code = 0
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    except RuntimeError as problem:
        trials.get_logger().error(str(problem))
    finally:
        trials.destroy_node()
        rclpy.try_shutdown()
    sys.exit(code)
