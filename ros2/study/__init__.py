"""The experiment of ros2/plan.md. It uses the logic of the nodes, also where ROS 2 is not installed."""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
sys.path[:0] = [str(HERE.parent/"src"/name) for name in ("aloha_sim", "act_policy") if str(HERE.parent/"src"/name) not in sys.path]
