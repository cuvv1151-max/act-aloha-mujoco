"""Two ViperX arms at a table in MuJoCo. The right arm picks up a red cube, the left arm takes it over.

The robot, the cube, the actuators and the camera are the files of gym-aloha 0.1.5 (assets/, see assets/LICENSE).
This module puts them to work with the plain mujoco package, because gym-aloha needs dm_control, whose
dependency labmaze has no build for Windows with Python 3.13.

An action holds 14 targets, for the left arm and then the right: six joint angles in radians and the
gripper's opening, 0 closed to 1 open. 50 actions a second, 400 actions (8 s) an episode.

Actions are rounded to 0.0001 before they are carried out and are stored as whole numbers. Every episode, a
demonstration or a trial of a policy, can therefore be played again from its record.
"""
from pathlib import Path

import mujoco
import numpy as np

SCENE = Path(__file__).resolve().parent.parent/"assets"/"bimanual_viperx_transfer_cube.xml"
VIEW = SCENE.parent/"view.png"
STEPS, SUBSTEPS, FPS = 400, 10, 50
GRAIN = 1e-4
HEIGHT, WIDTH = 480, 640
SHUT, OPEN = .01844, .058                     # finger positions, in metres, at gripper opening 0 and 1
START = np.array([0, -.96, 1.16, 0, -.3, 0, .02239, -.02239]*2)
ARM = np.r_[0:6, 8:14]                        # the arm joints in qpos and ctrl
GRIP = np.array([6, 14])                      # the left finger of each gripper; the right one mirrors it
STAGES = "nothing", "right hand touches the cube", "right hand lifts it", "left hand touches it", "left hand holds it"


def whole(actions):
    return np.rint(np.clip(actions, -3.2, 3.2)/GRAIN).astype(np.int16)


class Cell:
    def __init__(self, height=HEIGHT, width=WIDTH, shadows=None):
        """shadows: a smaller shadow map than the scene's 4096, for quick rehearsals without a GPU."""
        self.size, self.renderer = (height, width), None
        self.model = mujoco.MjModel.from_xml_path(str(SCENE))
        if shadows:
            self.model.vis.quality.shadowsize = shadows
            self.model.vis.quality.offsamples = 0
        self.data = mujoco.MjData(self.model)
        self.low, self.high = self.model.actuator_ctrlrange.T
        geom = lambda name: self.model.geom(name).id
        self.box, self.table = geom("red_box"), geom("table")
        self.left, self.right = geom("vx300s_left/10_left_gripper_finger"), geom("vx300s_right/10_right_gripper_finger")

    def reset(self, cube):
        """Both arms at their start pose and the cube at (x, y), 3 cm above the table, as in ACT's own code."""
        mujoco.mj_resetData(self.model, self.data)
        self.data.qpos[:16] = self.data.ctrl[:] = START
        self.data.qpos[16:] = [cube[0], cube[1], .05, 1, 0, 0, 0]
        mujoco.mj_forward(self.model, self.data)
        return self.joints()

    def joints(self):
        """The measured counterpart of an action."""
        q, out = self.data.qpos, np.empty(14)
        out[[0, 1, 2, 3, 4, 5, 7, 8, 9, 10, 11, 12]] = q[ARM]
        out[[6, 13]] = (q[GRIP]-SHUT)/(OPEN-SHUT)
        return out

    def step(self, action):
        """Hold the targets of a whole-number action for 20 ms. Returns the stage of the task, an index into STAGES."""
        action, ctrl = action*GRAIN, np.empty(16)
        ctrl[ARM] = action[[0, 1, 2, 3, 4, 5, 7, 8, 9, 10, 11, 12]]
        ctrl[GRIP] = action[[6, 13]]*(OPEN-SHUT)+SHUT
        ctrl[GRIP+1] = -ctrl[GRIP]
        self.data.ctrl[:] = np.clip(ctrl, self.low, self.high)
        mujoco.mj_step(self.model, self.data, SUBSTEPS)
        mujoco.mj_fwdPosition(self.model, self.data)    # contacts and poses of the state just reached
        return self.stage()

    def stage(self):
        """ACT's reward: 4 when the left finger touches the cube and the cube is off the table."""
        pairs = np.sort(self.data.contact.geom[:self.data.ncon], axis=1)
        touch = lambda other: bool((pairs == sorted((self.box, other))).all(1).any())
        table = touch(self.table)
        return (3 if table else 4) if touch(self.left) else (1 if table else 2) if touch(self.right) else 0

    @property
    def cube(self):
        return self.data.qpos[16:19].copy()

    def state(self):
        """Everything that the simulation needs to go on from here, in this or another Cell."""
        out = np.empty(mujoco.mj_stateSize(self.model, mujoco.mjtState.mjSTATE_INTEGRATION))
        mujoco.mj_getState(self.model, self.data, out, mujoco.mjtState.mjSTATE_INTEGRATION)
        return out

    def restore(self, state):
        mujoco.mj_setState(self.model, self.data, state, mujoco.mjtState.mjSTATE_INTEGRATION)
        mujoco.mj_fwdPosition(self.model, self.data)

    def image(self, camera="top"):
        if self.renderer is None:
            self.renderer = mujoco.Renderer(self.model, *self.size)
        self.renderer.update_scene(self.data, camera)
        return self.renderer.render().copy()

    def close(self):
        if self.renderer is not None:
            self.renderer.close()
            self.renderer = None


def replay(cell, cube, actions):
    """The stage after every whole-number action."""
    cell.reset(cube)
    return np.array([cell.step(a) for a in actions], np.int8)


def look(limit=12):
    """Draw the start and compare it with the stored picture: a black or broken picture must not go unnoticed."""
    import time

    from PIL import Image
    cell = Cell()
    cell.reset((.1, .5))
    seen = cell.image()
    start = time.time()
    for _ in range(10):
        cell.image()
    pace = (time.time()-start)*100
    from OpenGL import GL
    device = GL.glGetString(GL.GL_RENDERER).decode()
    if not VIEW.exists():
        Image.fromarray(seen).save(VIEW, optimize=True)
    apart = np.abs(seen.astype(int)-np.asarray(Image.open(VIEW)).astype(int)).mean()
    print(f"{device}: {pace:.0f} ms per picture, {apart:.2f} of 255 away from the stored one", flush=True)
    return apart < limit


if __name__ == "__main__":
    raise SystemExit(0 if look() else 1)
