"""The arms, the camera, the policy and one trial after another.

    ros2 launch act_bringup handover.launch.py weights:=standard-0.pt viewer:=true cube:="[0.1, 0.5]"
    ros2 launch act_bringup handover.launch.py weights:=standard-0.pt positions:=positions.json part:=dev log:=out realtime:=false length:=400

ACT_HOME must name the folder of the repository, where the package act is.
"""
import os

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, EmitEvent, OpaqueFunction, RegisterEventHandler, SetEnvironmentVariable
from launch.conditions import IfCondition
from launch.event_handlers import OnProcessExit
from launch.events import Shutdown
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node

ARGUMENTS = dict(
    weights=("", "the trained network"),
    lead=("0", "how many steps before the end of its plan the policy looks again"),
    stamped=("true", "whether the robot leaves out the steps of a plan that have gone by"),
    realtime=("true", "a step every 20 ms; otherwise time stands still while the policy thinks"),
    length=("600", "steps of a trial"),
    camera_every=("2", "steps between two pictures in real time"),
    height=("480", "of the picture"), width=("640", "of the picture"), shadows=("0", "size of the shadow map, 0 for that of the scene"),
    blank=("false", "a grey picture, for computers that cannot draw"),
    threads=("0", "CPU threads of the network, 0 for PyTorch's choice"),
    positions=("", "a JSON file with cube positions"), part=("dev", "which of its lists"),
    begin=("0", "the first position"), count=("0", "how many positions, 0 for all"), cube=("[0.1, 0.5]", "without a file: where the cube lies"),
    log=("", "a folder for the records"), viewer=("false", "a window with the arms"), patience=("90.0", "seconds to wait for the end of a trial"))


def nodes(context):
    get = {name: LaunchConfiguration(name) for name in ARGUMENTS}
    of = lambda *names: [{name: get[name] for name in names}]
    text = lambda *names: {name: str(get[name].perform(context)) for name in names}      # paths and names stay text
    trials = Node(package="act_bringup", executable="trials", output="screen",
                  parameters=[*of("begin", "count", "cube", "patience"), text("positions", "part", "log")])
    return [
        Node(package="aloha_sim", executable="robot", output="screen", parameters=[*of("realtime", "length", "camera_every"), text("log")]),
        Node(package="aloha_sim", executable="camera", output="screen", parameters=of("height", "width", "shadows", "blank")),
        Node(package="aloha_sim", executable="viewer", output="screen", condition=IfCondition(get["viewer"])),
        Node(package="act_policy", executable="policy", output="screen", parameters=[*of("lead", "stamped", "threads"), text("weights", "log")]),
        trials, RegisterEventHandler(OnProcessExit(target_action=trials, on_exit=[EmitEvent(event=Shutdown(reason="the trials are over"))]))]


def generate_launch_description():
    home = os.environ.get("ACT_HOME", os.getcwd())
    path = os.pathsep.join(p for p in (home, os.environ.get("PYTHONPATH", "")) if p)
    return LaunchDescription([*(DeclareLaunchArgument(name, default_value=value, description=about) for name, (value, about) in ARGUMENTS.items()),
                              SetEnvironmentVariable("PYTHONPATH", path), SetEnvironmentVariable("PYTHONUNBUFFERED", "1"), OpaqueFunction(function=nodes)])
