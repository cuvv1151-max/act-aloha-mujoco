# 从零写 ACT：双机械臂传方块

[English](README.md) · [训练前写定的方案](plan.md) · [![tests](https://github.com/cuvv1151-max/act-aloha-mujoco/actions/workflows/tests.yml/badge.svg)](https://github.com/cuvv1151-max/act-aloha-mujoco/actions/workflows/tests.yml)

仿真里的模仿学习。策略只看一个俯视相机和自己的关节角，从 50 段示范里学会用右臂夹起方块，再递给左臂。
策略是 [ACT](https://arxiv.org/abs/2304.13705)（Action Chunking with Transformers），用 PyTorch 从头写。

![脚本示范](docs/script.gif)

*训练用的脚本示范。脚本知道方块在哪，策略得自己看。*

**进度：**代码、500 个测试位置和判定标准已经写定。9 个模型还没有训练，所以这里还没有结果。

## 里面有什么

- **环境**（[`act/cell.py`](act/cell.py)）：ACT 论文仿真任务里的 ViperX 双臂和方块，直接用 `mujoco` 写，不依赖 dm_control，
  所以在 Windows + Python 3.13 上也能装。每一集都能按记录的动作原样重放。
- **示范**（[`act/demos.py`](act/demos.py)）：用逆运动学写的脚本，在本项目用到的 860 个位置上全部成功。
- **策略**（[`act/model.py`](act/model.py)）：ResNet18、Transformer 编码器和解码器，训练时带 CVAE，共 5,160 万参数。
  单元测试把 LeRobot 的权重放进来，输出和 LeRobot 相差不到 1e-5。
- **实验**（[`plan.md`](plan.md)）：标准 ACT、把一次输出的 100 步改成 10 步、去掉 CVAE。各训练 3 个种子，在 500 个位置上测试。

## 怎么跑

```
pip install -r requirements.txt
python -m unittest                     # 物理、网络、断点续训、打分
bash server.sh                         # 带显卡的 Linux：整个实验；中断后再运行一次就接着跑
bash server.sh --small                 # 用很小的网络走一遍同样的流程，几分钟，不需要显卡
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
| `act/lock.py`、`results/` | 测试位置和文件指纹，训练前固定 |
| `act/server.py`、`server.sh` | 在租来的显卡上跑完整个实验 |
| `tests/` | 单元测试，GitHub Actions 在 Linux 和 Windows 上自动跑 |

只有仿真，没有上过真机。代码用 MIT 许可；`assets/` 里的机械臂模型来自 gym-aloha（Apache-2.0）。
