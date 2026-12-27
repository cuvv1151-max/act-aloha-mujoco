"""ROS 2 in a folder of its own, with nothing but Python 3 to start from:   python ros2/install.py FOLDER

Fetches micromamba (4 MB, checked by its SHA-256) and lets it make the environment of environment.yml, about 340 MB of
downloads. No other Python and no setting of the computer is touched; deleting the folder removes everything.
Given again, it does nothing if the environment is complete.
"""
import hashlib
import io
import os
import subprocess
import sys
import tarfile
import time
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
SOURCES = "https://conda.anaconda.org/conda-forge", "https://mirrors.tuna.tsinghua.edu.cn/anaconda/cloud/conda-forge"
SYSTEMS = {"win32": ("win-64", "Library/bin/micromamba.exe", "9b5ac20d9ad5ad5ddd5da899c07560f62517276ed4c6dca9fde6f7f75e5dbce2"),
           "linux": ("linux-64", "bin/micromamba", "bfc2e3a414d651af7508c49998a12b5cf3c7029d56c5ef37c9a3248cd7faef78")}
# With the Microsoft runtime 14.52 every node that was given a file of parameters crashed in rcutils_strdup on processors
# without AVX-512. With 14.44 none did.
MORE = {"win32": ["vc14_runtime=14.44"], "linux": []}
PROOF = "import rclpy, torch, mujoco, message_filters, trajectory_msgs.msg; print('ROS 2', __import__('os').environ['ROS_DISTRO'], 'torch', torch.__version__, 'mujoco', mujoco.__version__)"


def fetch():
    """(the program, the source that sent it fastest)"""
    system, member, mark = SYSTEMS[sys.platform]
    found = []
    for source in SOURCES:
        try:
            start = time.time()
            with urllib.request.urlopen(f"{source}/{system}/micromamba-2.0.5-0.tar.bz2", timeout=60) as r:
                data = r.read()
            if hashlib.sha256(data).hexdigest() == mark:
                found.append((time.time()-start, source, data))
                print(f"  {source}: {len(data)/1e6/found[-1][0]:.1f} MB/s", flush=True)
                if found[-1][0] < 4:                                # fast enough: do not ask the others
                    break
            else:
                print(f"  {source}: not the expected file", flush=True)
        except OSError as problem:
            print(f"  {source}: {problem!r}", flush=True)
    if not found:
        raise SystemExit("micromamba 没有下载成功。检查网络后重新粘贴一次；还不行就把上面的内容发给我。")
    _, source, data = min(found)
    with tarfile.open(fileobj=io.BytesIO(data), mode="r:bz2") as t:
        return t.extractfile(member).read(), source


def works(program, folder):
    return subprocess.run([program, "run", "-p", folder/"env", "python", "-c", PROOF], env=own(folder)).returncode == 0


def own(folder):
    proxies = {f"{k}_proxy".upper(): v for k, v in urllib.request.getproxies().items() if k in ("http", "https")}      # those of the browser, which micromamba does not know
    rest = {k: v for k, v in os.environ.items() if k.upper() not in ("PYTHONHOME", "PYTHONPATH", "VIRTUAL_ENV", "__PYVENV_LAUNCHER__")}     # of the Python that called
    return dict(proxies, **rest, MAMBA_ROOT_PREFIX=str(folder/"cache"))


def main(folder):
    folder = Path(folder).resolve()
    folder.mkdir(parents=True, exist_ok=True)
    program, stamp = folder/("micromamba.exe" if sys.platform == "win32" else "micromamba"), folder/"made-from.txt"
    wanted = (HERE/"environment.yml").read_text(encoding="utf-8").replace("dependencies:\n", "dependencies:\n"+"".join(f"  - {name}\n" for name in MORE[sys.platform]))
    if program.exists() and stamp.exists() and stamp.read_text(encoding="utf-8") == wanted and works(program, folder):
        return program
    print("下载安装工具", flush=True)
    data, source = fetch()
    program.write_bytes(data)
    program.chmod(0o755)
    recipe = folder/"environment.yml"
    recipe.write_text(wanted.replace("- conda-forge", f"- {source}"), encoding="utf-8")
    for attempt in range(1, 4):                                     # what was downloaded stays in the cache
        print(f"安装 ROS 2（下载约 340 MB，第 {attempt} 次）", flush=True)
        if subprocess.run([program, "create", "-y", "-p", folder/"env", "-f", recipe], env=own(folder)).returncode == 0 and works(program, folder):
            stamp.write_text(wanted, encoding="utf-8")
            print(f"ROS 2 装好了：{folder}", flush=True)
            return program
        time.sleep(5)
    raise SystemExit("ROS 2 没有装成功。重新粘贴一次会接着下载；还不行就把上面的内容发给我。")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    main(sys.argv[1])
