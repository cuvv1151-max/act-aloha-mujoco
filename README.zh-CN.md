# 从零写 ACT：双机械臂传方块

[English](README.md) · 报告：[训练](docs/report.md)、[ROS 2](docs/ros2.md) · 事先写定的方案：[训练](plan.md)、[ROS 2](ros2/plan.md) · [![tests](https://github.com/cuvv1151-max/act-aloha-mujoco/actions/workflows/tests.yml/badge.svg)](https://github.com/cuvv1151-max/act-aloha-mujoco/actions/workflows/tests.yml) [![ros2](https://github.com/cuvv1151-max/act-aloha-mujoco/actions/workflows/ros2.yml/badge.svg)](https://github.com/cuvv1151-max/act-aloha-mujoco/actions/workflows/ros2.yml)

仿真里的模仿学习。策略只看一个俯视相机和自己的关节角，从 50 段示范里学会用右臂夹起方块，再递给左臂。策略是 [ACT](https://arxiv.org/abs/2304.13705)（Action Chunking with Transformers），用 PyTorch 从头写。训练好以后拆成 ROS 2 节点，在一台没有独立显卡的笔记本上按 50 Hz 实时跑。

![训练好的策略](docs/success.gif)

*训练好的策略在第 1 个测试位置上，右边是它看到的画面。它不知道方块的坐标。*

## 结果

| 策略 | 训练范围内，500 个位置 | 范围外最多 4 cm，200 个位置 |
|---|---:|---:|
| **标准 ACT**，一次输出 100 步 | **95.5%** | 24.5% |
| 去掉 CVAE | 93.4% | 22.2% |
| 标准 ACT，每 25 步重新看一眼 | 89.5% | 14.5% |
| 对照：照搬最近的示范 | 77.4% | 10.5% |
| 一次只输出 10 步 | 36.3% | 12.0% |

除了对照，每行都是三个种子的平均。测试位置都没有训练过。

- **动作分块是关键。** 一次 100 步比一次 10 步高 59.3 个百分点（95% 区间 55.9 到 62.7）。
- **去掉 CVAE 差别很小**，低 2.1 个百分点。示范由脚本生成，每个位置只有一种做法。
- **失败几乎都是因为没夹准。** 标准 ACT 在范围内的失败全部在离边缘 2 cm 以内。出了范围，手不会跟出去。

三条判定的标准在训练前写定：ACT 学会了，动作分块有用，脚本示范下 CVAE 影响不大。三条都成立，按更严的口径（最后一步左手仍拿着方块）算也一样。9,800 次测试的动作全部保存，另写的程序逐次重放，每一次的成败都和记录相同。

![各设置的成功率，以及标准 ACT 在哪些位置成功](docs/results.png)

*左：实心点是原作的成功标准，空心点是最后仍拿着方块。右：“+”是 50 段示范的位置，方框是训练范围。*

原理、失败分析和局限写在[实验报告](docs/report.md)里。

## 接进 ROS 2，在笔记本上实时跑

![实时跑的一次](docs/ros2.gif)

*笔记本上实时跑的第 1 次。下面的蓝条是网络在算的时候，手臂（灰条）没有停。*

手臂、相机和策略各是一个 ROS 2 节点，用标准消息通信。网络每次要算约 0.13 秒，手臂不等它：策略提前 0.5 秒看画面，机器人按时间戳跳过新动作里已经走过的步。

- **实时跑 300 次，成功率 96.7%**（95% 区间 94.7 到 98.7），平均每秒 50.0 步。
- **拆成节点没有改变动作。** 100 次、56 万个动作数值，和直接运行一个不差。
- **新动作怎么接很关键。** 动作晚到 0.5 秒时，跳过走过的步，成功率 97.1%；从新动作的第一步开始走，只有 69.1%。

![不同延迟下的成功率和用时，以及笔记本上的实际延迟](docs/ros2.png)

*灰色方框：停下来等。蓝点：提前看，跳过走过的步。橙色三角：提前看，从头执行。五角星：笔记本上实时跑。*

三条判定的标准同样在测试前写定，三条都成立，更严的口径也一样。15,500 次测试由另写的程序逐次重放，判定相同。详见 [ROS 2 报告](docs/ros2.md)，节点、话题和启动方法见 [ros2/README.md](ros2/README.md)。

## 里面有什么

- **环境**（[`act/cell.py`](act/cell.py)）：ACT 论文仿真任务里的 ViperX 双臂和方块，直接用 `mujoco` 写，不依赖 dm_control，所以在 Windows + Python 3.13 上也能装。每一集都能按记录的动作重放。
- **示范**（[`act/demos.py`](act/demos.py)）：用逆运动学写的脚本（[动画](docs/script.gif)），在本项目用到的 860 个位置上全部成功。
- **策略**（[`act/model.py`](act/model.py)）：ResNet18、Transformer 编码器和解码器，训练时带 CVAE，共 5,160 万参数。单元测试把 LeRobot 的权重放进来，输出和 LeRobot 相差不到 1e-5。
- **实验**（[`plan.md`](plan.md)）：标准 ACT、把一次输出的 100 步改成 10 步、去掉 CVAE，各训练 3 个种子。在一张 RTX 4090 D 上全程约 3.5 小时。

## 怎么跑

```
pip install -r requirements.txt
python -m unittest                     # 物理、网络、断点续训、打分
bash server.sh                         # 带显卡的 Linux：整个实验；中断后再运行一次就接着跑
bash server.sh --small                 # 用很小的网络走一遍同样的流程，几分钟，不需要显卡
python ros2/study/run.py --show        # Windows 或 Linux：装好 ROS 2，开窗口看两条手臂实时交接，需要训练好的权重
python ros2/study/run.py --small       # ROS 2 实验的缩小版，不需要权重
```

## 文件

| 路径 | 作用 |
|---|---|
| `act/cell.py` | 仿真工位：动作、相机、成功标准 |
| `act/demos.py` | 逆运动学、脚本、录制 |
| `act/model.py` | 网络和损失 |
| `act/train.py` | 训练一个策略 |
| `act/evaluate.py` | 闭环测试，多个同时跑，全部留记录 |
| `act/score.py` | 成功率、区间、判定 |
| `act/lock.py`、`results/` | 测试位置和文件指纹，训练前固定；每次测试的结果和汇总表 |
| `act/server.py`、`server.sh` | 在租来的显卡上跑完整个实验 |
| `ros2/` | ROS 2 的三个包，安装、实时测试和打分，测试结果 |
| `report/` | 两轮的独立核对、事后分析、图和动画 |
| `tests/` | 单元测试，GitHub Actions 在 Linux 和 Windows 上自动跑 |

只有仿真，没有上过真机。代码用 MIT 许可；`assets/` 里的机械臂模型来自 gym-aloha（Apache-2.0）。
