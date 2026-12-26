"""ACT, Action Chunking with Transformers, on a simulated hand-over between two robot arms."""
import os
import sys

if sys.platform == "linux":
    os.environ.setdefault("MUJOCO_GL", "egl")     # draw without a screen; must be set before mujoco is imported
