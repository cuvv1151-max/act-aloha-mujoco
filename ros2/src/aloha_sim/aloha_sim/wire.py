"""What the messages of this robot mean: time in steps of 20 ms, joints, and trajectories.

A trajectory is read as joint_trajectory_controller of ros2_control reads it. With the time stamp 0 it starts when it
arrives. With another time stamp its points belong to that moment, and those that have gone by are left out.
"""
from array import array

import numpy as np
from builtin_interfaces.msg import Duration, Time
from sensor_msgs.msg import Image, JointState
from trajectory_msgs.msg import JointTrajectory, JointTrajectoryPoint

from act.cell import ARM, FPS, GRAIN, GRIP, OPEN, SHUT, whole

STEP = 10**9//FPS                                                   # one step in nanoseconds
LINKS = "waist", "shoulder", "elbow", "forearm_roll", "wrist_angle", "wrist_rotate"
SIDES = "vx300s_left", "vx300s_right"
JOINTS = [f"{side}/{joint}" for side in SIDES for joint in (*LINKS, "left_finger", "right_finger")]       # as in MuJoCo's qpos
TARGETS = [f"{side}/{joint}" for side in SIDES for joint in (*LINKS, "gripper")]                          # as in an action


def stamp(step):
    return Time(sec=step*STEP//10**9, nanosec=step*STEP % 10**9)


def step_of(time):
    return round((time.sec*10**9+time.nanosec)/STEP)


def joint_state(step, position):
    message = JointState(name=list(JOINTS), position=position.tolist())
    message.header.stamp = stamp(step)
    return message


def observation(message):
    """The 14 numbers that the policy gets, from a JointState: twelve angles and the openings of the two grippers."""
    if message.name != JOINTS:
        raise ValueError("these are not the joints of the two arms")
    q, out = np.array(message.position), np.empty(14)
    out[[0, 1, 2, 3, 4, 5, 7, 8, 9, 10, 11, 12]] = q[ARM]
    out[[6, 13]] = (q[GRIP]-SHUT)/(OPEN-SHUT)
    return out


def picture(step, image):
    height, width, _ = image.shape
    message = Image(height=height, width=width, encoding="rgb8", step=3*width, data=array("B", image.tobytes()))
    message.header.stamp, message.header.frame_id = stamp(step), "top"
    return message


def pixels(message):
    if message.encoding != "rgb8":
        raise ValueError(f"a picture in {message.encoding}, not in rgb8")
    return np.frombuffer(message.data, np.uint8).reshape(message.height, message.width, 3)


def trajectory(actions, episode, step=None):
    """actions: whole numbers (k, 14). step: the moment that the policy saw; None to start on arrival."""
    message = JointTrajectory(joint_names=list(TARGETS))
    message.header.frame_id = episode
    if step is not None:
        message.header.stamp = stamp(step)
    for k, row in enumerate((actions*GRAIN).tolist(), 1):
        message.points.append(JointTrajectoryPoint(positions=row, time_from_start=Duration(sec=k*STEP//10**9, nanosec=k*STEP % 10**9)))
    return message


def actions_of(message):
    """The whole numbers back from a trajectory. ValueError if it is not one for these arms at 50 points a second."""
    if sorted(message.joint_names) != sorted(TARGETS) or not message.points:
        raise ValueError("not a trajectory for the joints of the two arms")
    times = [p.time_from_start.sec*10**9+p.time_from_start.nanosec for p in message.points]
    if times != [k*STEP for k in range(1, len(times)+1)]:
        raise ValueError(f"the points must be {STEP//10**6} ms apart and begin {STEP//10**6} ms after the start")
    values = np.array([p.positions for p in message.points], float)
    if values.shape != (len(times), 14) or not np.isfinite(values).all():
        raise ValueError("every point needs 14 finite positions")
    return whole(values[:, [message.joint_names.index(name) for name in TARGETS]])
