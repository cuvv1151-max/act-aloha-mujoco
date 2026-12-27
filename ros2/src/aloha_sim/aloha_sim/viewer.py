"""A window that shows the arms while they move. The mouse turns and moves the view.

    subscribes  /joint_states, /cube
"""
import mujoco
import mujoco.viewer
import rclpy
from geometry_msgs.msg import PoseStamped
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from sensor_msgs.msg import JointState

from act.cell import Cell

from .parent import leave_with_parent


class Viewer(Node):
    def __init__(self, cell):
        super().__init__("viewer")
        self.data = cell.data
        self.create_subscription(JointState, "joint_states", self.arms, 1)
        self.create_subscription(PoseStamped, "cube", self.cube, 1)

    def arms(self, message):
        self.data.qpos[:16] = message.position

    def cube(self, message):
        p, q = message.pose.position, message.pose.orientation
        self.data.qpos[16:] = [p.x, p.y, p.z, q.w, q.x, q.y, q.z]


def main():
    leave_with_parent()
    rclpy.init()
    cell = Cell()
    cell.reset((.1, .5))
    node = Viewer(cell)
    try:
        with mujoco.viewer.launch_passive(cell.model, cell.data, show_left_ui=False, show_right_ui=False) as window:
            with window.lock():
                window.cam.lookat[:], window.cam.distance, window.cam.azimuth, window.cam.elevation = (0, .5, .12), 1.5, 90, -28
            while window.is_running() and rclpy.ok():
                for _ in range(4):
                    rclpy.spin_once(node, timeout_sec=.005)
                with window.lock():
                    mujoco.mj_kinematics(cell.model, cell.data)
                window.sync()
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()
