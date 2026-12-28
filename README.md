# ACT from scratch: two robot arms hand over a cube

[中文](README.zh-CN.md) · in Chinese: reports on [training](docs/report.md) and [ROS 2](docs/ros2.md), designs fixed beforehand for [training](plan.md) and [ROS 2](ros2/plan.md) · [![tests](https://github.com/cuvv1151-max/act-aloha-mujoco/actions/workflows/tests.yml/badge.svg)](https://github.com/cuvv1151-max/act-aloha-mujoco/actions/workflows/tests.yml) [![ros2](https://github.com/cuvv1151-max/act-aloha-mujoco/actions/workflows/ros2.yml/badge.svg)](https://github.com/cuvv1151-max/act-aloha-mujoco/actions/workflows/ros2.yml)

Imitation learning in simulation. A policy sees one camera and its own joints, and learns from 50 demonstrations to pick
up a cube with the right arm and pass it to the left arm. The policy is
[ACT](https://arxiv.org/abs/2304.13705) (Action Chunking with Transformers), written here in plain PyTorch. The trained
policy then runs as a set of ROS 2 nodes, in real time at 50 Hz on a laptop without a graphics card.

![The trained policy](docs/success.gif)

*The trained policy at the first test position, with the picture that it sees on the right. Nobody tells it where the cube is.*

## Results

| Policy | Inside the training square, 500 positions | Up to 4 cm outside it, 200 positions |
|---|---:|---:|
| **Standard ACT**, 100 steps at a time | **95.5 %** | 24.5 % |
| Without the CVAE | 93.4 % | 22.2 % |
| Standard ACT, looks again every 25 steps | 89.5 % | 14.5 % |
| Control: copies the nearest demonstration | 77.4 % | 10.5 % |
| 10 steps at a time | 36.3 % | 12.0 % |

Every row but the control is the mean of three seeds. No test position was trained on.

- **Action chunking matters most.** 100 steps at a time beat 10 by 59.3 points (95 % interval 55.9 to 62.7).
- **The CVAE hardly matters here:** 2.1 points less without it. The demonstrations come from a script, with one way to do the
  task at each position.
- **Nearly every failure is a grasp beside the cube.** Inside the square, standard ACT fails only within 2 cm of its edge.
  Outside, the hand does not follow the cube.

The criteria for three verdicts were fixed before training: ACT learns the task, chunking helps, and the CVAE matters little
for scripted demonstrations. All three hold, also by a stricter criterion, that the left hand still has the cube at the last
step. A separate program played all 9,800 recorded trials again and found the same outcome in every one.

![Success of every setting, and where standard ACT succeeds](docs/results.png)

## ROS 2, in real time on a laptop

![A trial in real time](docs/ros2.gif)

*The first trial in real time on the laptop. The arms (grey) keep moving while the network computes (blue).*

The arms, the camera and the policy are ROS 2 nodes that exchange standard messages. The network takes about 0.13 s for
each plan, and the arms do not wait for it: the policy looks 0.5 s before its plan ends, the new plan carries the time of
that look, and the robot skips the steps that it has made meanwhile.

- **96.7 % of 300 trials in real time succeed** (95 % interval 94.7 to 98.7), at 50.0 steps a second.
- **The nodes do not change the policy.** Over 100 trials, all 560,000 numbers of its actions equal those of a run without ROS.
- **How a late plan is joined matters.** With plans 0.5 s late, 97.1 % succeed when the steps already made are skipped, and
  69.1 % when every plan starts from its first step.

![Success and time against the delay, and the delays measured on the laptop](docs/ros2.png)

Here too the criteria for three verdicts were fixed before the test, and all three hold, also by the stricter criterion. A separate
program played all 15,500 trials again and came to the same verdicts. Nodes, topics and how to start them: [ros2/README.md](ros2/README.md) (Chinese).

## What is in it

- **Environment** ([`act/cell.py`](act/cell.py)): the ViperX arms and the task of ACT's simulated cube transfer, on the plain
  `mujoco` package. No dm_control, so it also installs on Windows with Python 3.13. Every episode can be played again
  from its recorded actions.
- **Demonstrations** ([`act/demos.py`](act/demos.py)): a script with inverse kinematics ([animation](docs/script.gif)). It succeeds
  at all 860 positions that this project uses.
- **Policy** ([`act/model.py`](act/model.py)): ResNet18, Transformer encoder and decoder, and a CVAE during training.
  51.6 million parameters. A test copies LeRobot's weights into it and gets LeRobot's actions back, to within 1e-5.
- **Experiment** ([`plan.md`](plan.md)): standard ACT, chunks of 10 instead of 100 steps, and ACT without its CVAE, three
  seeds each. About 3.5 hours on one RTX 4090 D.

## Run it

```
pip install -r requirements.txt
python -m unittest                     # physics, network, training that resumes exactly, scoring
bash server.sh                         # Linux with a GPU: the whole experiment, and again after an interruption
bash server.sh --small                 # the same chain with a tiny network, a few minutes without a GPU
python ros2/study/run.py --show        # Windows or Linux: installs ROS 2 and shows the arms in real time; needs trained weights
python ros2/study/run.py --small       # a small version of the ROS 2 experiment, without weights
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
| `act/lock.py`, `results/` | test positions and fingerprints, fixed before training; the outcome of every trial and the tables |
| `act/server.py`, `server.sh` | the whole experiment on a rented GPU |
| `ros2/` | the three ROS 2 packages, their installation, the tests in real time, and the results |
| `report/` | separate checks of both experiments, analyses after the fact, figures and animations |
| `tests/` | unit tests, run by GitHub Actions on Linux and Windows |

Simulation only: nothing here has run on a real robot. Code under the MIT licence; the robot models in `assets/` are from
gym-aloha (Apache-2.0).
