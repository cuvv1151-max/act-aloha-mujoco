#!/usr/bin/env bash
# The whole experiment on a GPU server (plan.md):   bash server.sh
# After an interruption give the same command again: finished steps are skipped.
# --small rehearses the same chain in a few minutes, without a GPU.
cd "$(dirname "$0")" || exit 1
log=server.log
export OMP_NUM_THREADS=2 OMP_WAIT_POLICY=PASSIVE OPENBLAS_NUM_THREADS=1 LP_NUM_THREADS=1   # many processes share the cores
running() { [ -f server.pid ] && grep -qa "act.server" "/proc/$(cat server.pid)/cmdline" 2>/dev/null; }
if running; then
  echo "程序正在后台运行，下面是它的输出。"
else
  python -c 'import sys; sys.exit(sys.version_info < (3, 11))' || { echo "需要 Python 3.11 以上：请换成 PyTorch / Python 3.12 的镜像。"; exit 1; }
  python -c 'import torch' || { echo "这个镜像里没有 PyTorch：请换成 PyTorch / Python 3.12 的镜像。"; exit 1; }
  python -c 'import mujoco, PIL, safetensors; assert mujoco.__version__ == "4.2.0"' 2>/dev/null || pip install -q mujoco==4.2.0 numpy pillow safetensors
  python -c 'import mujoco, PIL, safetensors' || { echo "安装没有成功，请重新粘贴一次命令。"; exit 1; }
  look() { MUJOCO_GL=$1 python -m act.cell >/tmp/look.txt 2>&1 && { echo "渲染方式 $1：$(tail -1 /tmp/look.txt)"; export MUJOCO_GL=$1; }; }
  if ! look "${MUJOCO_GL:-egl}"; then
    echo "这台机器还不能画图，安装渲染库（约 1 分钟）"
    { apt-get update -qq && apt-get install -y -qq libegl1 libgl1 libgl1-mesa-dri libosmesa6; } >/tmp/apt.txt 2>&1
    look egl || look osmesa || { tail -5 /tmp/apt.txt /tmp/look.txt; echo "画图库装不上，请把上面的内容发给我。"; exit 1; }
  fi
  pkill -f "act.train $PWD/" 2>/dev/null               # trainings that a killed run left behind
  nohup setsid python -m act.server "$@" >>"$log" 2>&1 &
  echo $! >server.pid
  echo "已在后台启动，关掉这个窗口也会继续。"
fi
echo "按 Ctrl+C 只停止显示，不会停止程序。想再看进度，重新粘贴同一条命令。"
touch "$log"
tail -n 40 -f --pid="$(cat server.pid)" "$log"
