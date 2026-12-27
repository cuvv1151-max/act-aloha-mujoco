"""The camera above the table. It draws what it would see at a moment for which /joint_states and /cube have come.

    subscribes  /joint_states   sensor_msgs/JointState
                /cube           geometry_msgs/PoseStamped
    publishes   /top/image_raw  sensor_msgs/Image           rgb8, with the time stamp of that moment

The drawing has a process of its own, so that it cannot hold up the arms. On a real robot the driver of the camera
takes the place of this node. blank: a grey picture instead, for computers that cannot draw.
"""
import mujoco
import numpy as np
import rclpy
from geometry_msgs.msg import PoseStamped
from message_filters import Subscriber, TimeSynchronizer
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from sensor_msgs.msg import Image, JointState

from act.cell import HEIGHT, WIDTH, Cell

from . import wire
from .parent import leave_with_parent


class Camera(Node):
    def __init__(self):
        super().__init__("camera")
        for name, value in dict(height=HEIGHT, width=WIDTH, shadows=0, blank=False).items():
            self.declare_parameter(name, value)
        height, width, shadows, self.blank = (self.get_parameter(n).value for n in ("height", "width", "shadows", "blank"))
        self.cell = Cell(height, width, shadows or None)
        self.grey = np.full((height, width, 3), 128, np.uint8)
        self.draw([0.]*16, [.1, .5, .02, 1, 0, 0, 0])               # the first picture takes longest: before anybody waits for it
        self.out = self.create_publisher(Image, "top/image_raw", 1)
        both = Subscriber(self, JointState, "joint_states", qos_profile=200), Subscriber(self, PoseStamped, "cube", qos_profile=1)
        self.together = TimeSynchronizer(both, 200)
        self.together.registerCallback(self.look)

    def draw(self, joints, cube):
        if self.blank:
            return self.grey
        self.cell.data.qpos[:] = [*joints, *cube]
        mujoco.mj_fwdPosition(self.cell.model, self.cell.data)
        return self.cell.image()

    def look(self, joints, cube):
        p, q = cube.pose.position, cube.pose.orientation
        self.out.publish(wire.picture(wire.step_of(joints.header.stamp), self.draw(joints.position, [p.x, p.y, p.z, q.w, q.x, q.y, q.z])))


def main():
    leave_with_parent()
    rclpy.init()
    camera = Camera()
    try:
        rclpy.spin(camera)                                          # in the main thread, where the drawing began
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        camera.cell.close()
        camera.destroy_node()
        rclpy.try_shutdown()
