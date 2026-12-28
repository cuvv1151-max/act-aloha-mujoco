# ACT 的 ROS 2 节点

两条仿真手臂、顶部相机和 ACT 策略各是一个 ROS 2 节点，用标准消息通信。策略看一次画面，给出 100 步动作，发成一条 `JointTrajectory`；手臂每 20 毫秒走一步，不等网络。

## 启动

需要上一轮训练好的权重：把 `server.sh` 打出的 `act_results.zip` 放在仓库根目录。然后在 Windows 的 CMD 或 Linux 里，用任意一个 Python 3：

```
python ros2/study/run.py --show
```

第一次会把 ROS 2 Jazzy 装进 `~/act-ros2`（下载约 340 MB，不需要管理员权限，不动电脑上别的 Python；删掉这个文件夹就等于卸载），编译三个包，然后开一个窗口，两条手臂按真机的速度交接五次方块。

电脑上已经有 ROS 2 的话，也可以按平常的办法：

```
export ACT_HOME=$PWD                                       # act/ 所在的文件夹
colcon build --base-paths ros2/src && source install/setup.bash
ros2 launch act_bringup handover.launch.py weights:=runs/standard-0/step40000.pt lead:=25 viewer:=true
```

## 节点和话题

| 节点 | 收 | 发 |
|---|---|---|
| `robot` 手臂（MuJoCo） | `/arms/joint_trajectory` | `/joint_states`、`/cube`、`/episode`、`/outcome`、`/clock` |
| `camera` 顶部相机 | `/joint_states`、`/cube` | `/top/image_raw` |
| `policy` ACT | `/top/image_raw`、`/joint_states`、`/episode` | `/arms/joint_trajectory` |
| `trials` 一次接一次地试 | `/outcome` | 服务 `/policy/ready`、`/reset` |
| `viewer` 窗口，可以不开 | `/joint_states`、`/cube` | |

- 画面和关节角按时间戳配对（`message_filters`），策略用的总是同一时刻的两样东西。
- `/episode` 是“锁存”的（`TRANSIENT_LOCAL`）：策略中途重启，也能知道现在是哪一次。
- 节点启动以后要过一会儿才互相听得见。`/policy/ready` 确认画面、关节角和动作这一圈都通了，才开始第一次。
- `/cube` 是仿真的真值，只给相机画图用，策略收不到。
- 换成真机时，`robot` 和 `camera` 由手臂和相机的驱动代替，`policy` 不用改。

## 网络在算的时候，手臂怎么办

轨迹的时间戳按 ros2_control 的关节轨迹控制器来理解：是 0，就从收到时开始执行；不是 0，轨迹就属于那个时刻，已经过去的点跳过。启动参数 `lead` 和 `stamped` 决定怎么接新动作：

| | `lead` | `stamped` | |
|---|---|---|---|
| 停下来等 | `0` | `true` | 旧动作走完才看，新动作到之前手臂不动 |
| 边做边想 | `25` | `true` | 提前 25 步看，机器人跳过这段时间里走过的步 |
| 从头执行 | `25` | `false` | 同样提前看，却从新动作的第一步开始：容易犯的错误，用来对照 |

其他参数：`realtime:=false` 让仿真时间停下来等策略，结果和电脑快慢无关；`cube:="[0.1, 0.5]"` 指定方块的位置；`log:=文件夹` 记下每一步。全部参数见 `ros2 launch act_bringup handover.launch.py --show-args`。

## 看它在干什么

一个窗口里跑着 `--show`，在另一个窗口里：

```
python ros2/study/run.py --shell
ros2 node list
ros2 topic hz /joint_states
ros2 topic echo /outcome
ros2 bag record -s mcap -o handover /joint_states /arms/joint_trajectory /outcome
```

## 测试

```
python -m unittest tests.test_ros2          # 不需要 ROS：什么时候看、怎么接新动作、打分
python ros2/study/run.py --test             # 需要 ROS：消息、超时、策略中途重启、退出后不留进程
python ros2/study/run.py --small            # 整个实验的缩小版，约 1 分钟
```

GitHub 上每次提交都会在 Linux 和 Windows 上重新装一遍 ROS 2，把后两条跑一遍。

## 实验

方案在 [plan.md](plan.md)，测试开始之前写定，程序的指纹在 `study/lock.json`。三条判定都成立：

- 拆成节点以后，100 次的 56 万个动作数值和直接运行一个不差。
- 动作晚到 0.5 秒：边做边想成功 97.1%，没有延迟 96.5%，从头执行 69.1%。
- 笔记本上实时跑 300 次：成功 96.7%，平均每秒 50.0 步；从拍下画面到手臂按新动作走，中位数 0.16 秒，最慢 0.32 秒。

原因、延迟的分布和局限写在[报告](../docs/ros2.md)里，每次测试的结果在 `results/`。
