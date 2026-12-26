# ACT from scratch: two robot arms hand over a cube

[中文](README.zh-CN.md) · [design, fixed before training](plan.md) (Chinese) · [![tests](https://github.com/cuvv1151-max/act-aloha-mujoco/actions/workflows/tests.yml/badge.svg)](https://github.com/cuvv1151-max/act-aloha-mujoco/actions/workflows/tests.yml)

Imitation learning in simulation. A policy sees one camera and its own joints, and learns from 50 demonstrations to pick
up a cube with the right arm and pass it to the left arm. The policy is
[ACT](https://arxiv.org/abs/2304.13705) (Action Chunking with Transformers), written here in plain PyTorch.

![A scripted demonstration](docs/script.gif)

*A scripted demonstration, as used for training. The script knows where the cube is. The policy has to see it.*

**Status:** the code, the 500 test positions and the rules for the verdicts are fixed. The nine trainings have not run yet,
so there are no results here.

## What is in it

- **Environment** ([`act/cell.py`](act/cell.py)): the ViperX arms and the task of ACT's simulated cube transfer, on the plain
  `mujoco` package. No dm_control, so it also installs on Windows with Python 3.13. Every episode can be played again
  exactly from its recorded actions.
- **Demonstrations** ([`act/demos.py`](act/demos.py)): a script with inverse kinematics. It succeeds at all 860 positions
  that this project uses.
- **Policy** ([`act/model.py`](act/model.py)): ResNet18, Transformer encoder and decoder, and a CVAE during training.
  51.6 million parameters. A test copies LeRobot's weights into it and gets LeRobot's actions back, to within 1e-5.
- **Experiment** ([`plan.md`](plan.md)): standard ACT, chunks of 10 instead of 100 steps, and ACT without its CVAE. Three
  seeds each, 500 test positions.

## Run it

```
pip install -r requirements.txt
python -m unittest                     # physics, network, training that resumes exactly, scoring
bash server.sh                         # Linux with a GPU: the whole experiment, and again after an interruption
bash server.sh --small                 # the same chain with a tiny network, a few minutes without a GPU
```

## Files

| Path | What it does |
|---|---|
| `act/cell.py` | the simulated workcell, its actions, camera and success criterion |
| `act/demos.py` | inverse kinematics, the script, recording |
| `act/model.py` | the network and its loss |
| `act/train.py` | training one policy |
| `act/evaluate.py` | closed-loop trials, many at a time, all recorded |
| `act/score.py` | success rates, intervals, verdicts |
| `act/lock.py`, `results/` | test positions and fingerprints, fixed before training |
| `act/server.py`, `server.sh` | the whole experiment on a rented GPU |
| `tests/` | unit tests, run by GitHub Actions on Linux and Windows |

Simulation only: nothing here has run on a real robot. Code under the MIT licence; the robot models in `assets/` are from
gym-aloha (Apache-2.0).
