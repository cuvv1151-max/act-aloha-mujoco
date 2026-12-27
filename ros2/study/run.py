"""The whole experiment of ros2/plan.md on one computer.

    python ros2/study/run.py                # install ROS 2 if need be, then everything
    python ros2/study/run.py --small        # the same chain with a tiny network and few trials
    python ros2/study/run.py --small --blank        # and without drawing, for computers that cannot
    python ros2/study/run.py --test         # the tests of the nodes

Any Python 3 can start it. Finished parts are skipped, so the same command goes on after an interruption.
"""
import argparse
import ctypes
import json
import os
import platform
import shutil
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
HOME = Path(os.environ.get("ACT_ROS2", Path.home()/"act-ros2"))                # short, because paths on Windows are limited
WINDOWS = sys.platform == "win32"
SEEDS, LEAD, LIVE = (0, 1, 2), 25, 300


def say(text):
    print(time.strftime("%H:%M"), text, flush=True)


def bootstrap():
    """Install ROS 2, build the three packages, and start this file again inside that environment."""
    sys.path.insert(0, str(ROOT/"ros2"))
    import install
    say("1/6 准备环境")
    program = install.main(HOME)
    env = dict(install.own(HOME), ACT_HOME=str(ROOT), PYTHONPATH=str(ROOT), PYTHONUTF8="1", PYTHONDONTWRITEBYTECODE="1", COLCON_LOG_LEVEL="40",
               ROS_AUTOMATIC_DISCOVERY_RANGE="LOCALHOST", MKL_CBWR="AUTO")             # the nodes talk only on this computer; the same input gives the same output
    env.pop("PYTHONHOME", None)
    inside = [program, "run", "-p", HOME/"env"]
    place = HOME/"ws"
    shutil.rmtree(place, ignore_errors=True)
    shutil.copytree(ROOT/"ros2"/"src", place/"src", ignore=shutil.ignore_patterns("__pycache__"), dirs_exist_ok=True)      # colcon cannot build across two drives
    built = subprocess.run([*inside, "colcon", "build", "--merge-install"], env=env, cwd=place, capture_output=True, text=True, encoding="utf-8", errors="replace")
    if built.returncode:
        raise SystemExit(f"三个 ROS 2 包没有编译成功，把下面的内容发给我：\n{built.stdout[-1500:]}\n{built.stderr[-3000:]}")
    # the workspace adds its folders to the environment by a script of its own; what it changes is read back
    show = "import json, os; print('@@'+json.dumps(dict(os.environ)))"
    if WINDOWS:
        script = place/"show.cmd"
        script.write_text(f'@call "{place/"install"/"local_setup.bat"}"\r\n@python -c "{show}"\r\n')
        shown = subprocess.run([*inside, "cmd", "/c", script], env=env, capture_output=True, text=True, encoding="utf-8", errors="replace")
    else:
        shown = subprocess.run([*inside, "bash", "-c", f'source "{place/"install"/"local_setup.bash"}" && python -c "{show}"'], env=env, capture_output=True, text=True)
    line = [x for x in shown.stdout.splitlines() if x.startswith("@@")]
    if not line:
        raise SystemExit(f"读不到 ROS 2 的环境，把下面的内容发给我：\n{shown.stdout[-1500:]}\n{shown.stderr[-1500:]}")
    env = json.loads(line[0][2:])
    env["PYTHONPATH"] = os.pathsep.join([str(ROOT), *(p for p in env.get("PYTHONPATH", "").split(os.pathsep) if p and p != str(ROOT))])
    python = shutil.which("python", path=env["PATH"])
    raise SystemExit(subprocess.run([python, "-m", "ros2.study.run", "--inside", *sys.argv[1:]], env=env, cwd=ROOT).returncode)


class Experiment:
    def __init__(self, small, blank):
        self.small, self.blank = small, blank
        self.out = ROOT/"ros2"/("out-small" if small else "out")
        self.places = ROOT/"ros2"/"study"/"positions.json", ROOT/"results"/"positions.json"
        self.archive = ROOT/("ros2_small.zip" if small else "ros2_results.zip")
        self.picture = ["height:=60", "width:=80", "shadows:=256", "camera_every:=4"] if small else []
        self.log = self.out/"nodes.log"

    def run(self):
        say("2/6 检查")
        self.check()
        say("3/6 逐步同步：和不经过 ROS 2 的结果逐个比较")
        self.same()
        say("4/6 实时运行。这一步要量时间，先不要用电脑")
        self.live()
        say("5/6 不同的延迟。从这一步开始可以正常用电脑，只是会慢一些")
        self.late()
        say("6/6 统计并打包")
        self.finish()

    # ------------------------------------------------------------ the steps

    def check(self):
        from ros2.study import lock
        if not self.small and (changed := lock.check()):
            raise SystemExit(f"这些文件和锁定时不一致，先不要跑，把这行发给我：{', '.join(changed)}")
        import mujoco
        import torch
        self.out.mkdir(parents=True, exist_ok=True)
        self.torch, self.cores = torch, os.cpu_count()
        self.weights = self.find()
        if not self.small and not plugged():
            raise SystemExit("没有插电源，量出来的时间不能用。请插上电源，再重新粘贴一次。")
        device = "blank"
        if not self.blank:
            done = subprocess.run([sys.executable, "-m", "act.cell"], capture_output=True, text=True, cwd=ROOT)
            device = done.stdout.strip().splitlines()[-1] if done.stdout.strip() else done.stderr[-800:]
            if done.returncode:
                raise SystemExit(f"这台电脑画出来的画面不对，先不要跑，把这行发给我：{device}")
        self.threads = self.speed()
        machine = dict(system=platform.platform(), processor=processor(), cores=self.cores, python=platform.python_version(), torch=torch.__version__, mujoco=mujoco.__version__,
                       ros=os.environ.get("ROS_DISTRO"), renderer=device, threads=self.threads, seeds=sorted(self.weights))
        say(f"  {machine['processor']}，{self.cores} 核；画面：{device}")
        say(f"  策略用 {self.threads} 个线程；权重：种子 {'、'.join(map(str, machine['seeds']))}")
        (self.out/"machine.json").write_text(json.dumps(machine, indent=1, ensure_ascii=False)+"\n", encoding="utf-8")
        self.rehearse()

    def find(self):
        """{seed: weights}. Every file has to act as the network of that seed did on the server."""
        import io
        import zipfile
        from dataclasses import asdict

        import numpy as np

        from act.model import ACT, Config
        from act.train import load
        folder, found = self.out/"weights", {}
        folder.mkdir(exist_ok=True)
        if self.small:
            self.torch.manual_seed(0)
            config = Config(chunk=100, width=32, hidden=64, encoder=1, height=60, image_width=80)
            self.torch.save(dict(config=asdict(config), model=ACT(config).state_dict()), folder/"standard-0.pt")
            return {0: folder/"standard-0.pt"}
        source = ROOT/"act_results.zip"
        if not source.exists():
            raise SystemExit("文件夹里没有 act_results.zip，上一轮的结果包。请把它放回 act-aloha-mujoco 文件夹。")
        with zipfile.ZipFile(source) as z:
            if not (folder/"standard-0.pt").exists():
                (folder/"part").write_bytes(z.read("runs/standard-0/step40000.pt"))
                (folder/"part").replace(folder/"standard-0.pt")
            for seed in SEEDS:
                path = folder/"standard-0.pt" if seed == 0 else ROOT/f"standard-{seed}.pt"
                if not path.exists():
                    continue
                if not (folder/f"seen-{seed}").exists():
                    with z.open(f"records/standard-{seed}.npz") as f, np.load(io.BytesIO(f.read())) as record:
                        cubes, actions = record["cubes"][:3], record["actions"][:3, :100]
                    from act.cell import Cell, whole
                    cell, model, apart = Cell(), load(path), 0
                    for cube, theirs in zip(cubes, actions):
                        joints = cell.reset(tuple(cube))
                        mine = whole(model.act(self.torch.from_numpy(cell.image()[None]), self.torch.from_numpy(joints[None]).float())[0].numpy())
                        apart = max(apart, int(np.abs(mine.astype(int)-theirs)[:, [0, 1, 2, 3, 4, 5, 7, 8, 9, 10, 11, 12]].max()))
                    cell.close()
                    if apart > 300:                                 # 0.03 rad; another seed is ten times as far away
                        raise SystemExit(f"{path.name} 不是种子 {seed} 的权重（动作相差 {apart/1e4:.2f} 弧度）。把它移走，或者换成对的文件，再重新粘贴一次。")
                    (folder/f"seen-{seed}").write_text(str(apart))
                found[seed] = path
        return found

    def speed(self):
        """The number of threads with which the network answers fastest."""
        import numpy as np

        from act.train import load
        stored = self.out/"threads.json"
        if not stored.exists():
            model = load(self.weights[0])
            c, found = model.config, {}
            image, joints = self.torch.zeros((1, c.height, c.image_width, 3), dtype=self.torch.uint8), self.torch.zeros((1, 14))
            for threads in sorted({min(self.cores, t) for t in (2, 4, 6, 8)}):
                self.torch.set_num_threads(threads)
                spent = []
                for _ in range(25):
                    start = time.perf_counter()
                    model.act(image, joints)
                    spent.append(time.perf_counter()-start)
                found[threads] = round(1000*float(np.median(spent[5:])), 1)
            stored.write_text(json.dumps(found))
        found = {int(k): v for k, v in json.loads(stored.read_text()).items()}
        say("  策略想一次要：" + "，".join(f"{k} 个线程 {v:.0f} 毫秒" for k, v in found.items()))
        return min(found, key=found.get)

    def rehearse(self):
        """Two trials in real time and one in step on development positions: a problem shows now and not in an hour."""
        import numpy as np
        if (self.out/"rehearsed").exists():
            return
        place = self.out/"rehearsal"
        shutil.rmtree(place, ignore_errors=True)
        self.launch("试跑，实时", place/"live", 0, 2, part="dev", realtime="true", lead=LEAD, length=450 if not self.small else 120)
        self.launch("试跑，逐步同步", place/"same", 0, 1, part="dev", realtime="false", length=400)
        with np.load(place/"live"/"dev-001.npz") as f:
            gap = float(np.median(np.diff(f["when"])))/1e6
        if not 19 < gap < 21 and not self.small:
            raise SystemExit(f"每一步应该是 20 毫秒，实际是 {gap:.1f} 毫秒。先不要跑，把这行发给我。")
        say(f"  试跑通过：每一步 {gap:.2f} 毫秒")
        (self.out/"rehearsed").write_text("")

    def same(self):
        count = 2 if self.small else 100
        self.launch("逐步同步", self.out/"same", 0, count, part="dev", realtime="false", length=400)
        if not (self.out/"same.json").exists():
            from ros2.study import same
            found = same.main(self.weights[0], self.out/"same", self.out/"same.json", self.threads, self.blank, 256 if self.small else None)
            say(f"  {found['trials']} 次、{found['numbers']:,} 个动作数值，不同的有 {found['numbers_that_differ']} 个")

    def live(self):
        seeds, whole = sorted(self.weights), 3 if self.small else LIVE
        share, length = whole//len(seeds), 120 if self.small else 450
        for k, seed in enumerate(seeds):
            self.launch(f"边做边想，种子 {seed}", self.out/"live"/f"ahead-{seed}", k*share, share, seed, realtime="true", lead=LEAD, length=length)
        self.launch("停下来等，种子 0", self.out/"live"/"wait-0", 0, 1 if self.small else 100, realtime="true", lead=0, length=120 if self.small else 500)

    def late(self):
        if self.blank:
            return
        from ros2.study.score import CASES
        for seed, weights in sorted(self.weights.items()):
            place = self.out/"late"/f"standard-{seed}"
            command = [sys.executable, "-m", "ros2.study.late", weights, place, "--part", "test", "--workers", max(2, min(self.cores, 12)), "--ways", *(f"{w}:{n}" for w, n in CASES)]
            if self.small:
                command += ["--small"]
            say(f"  种子 {seed}")
            if subprocess.run([str(c) for c in command], cwd=ROOT).returncode:
                raise SystemExit("这一步停了。重新粘贴一次会接着跑；还不行就把上面的内容发给我。")

    def finish(self):
        import hashlib
        import zipfile
        if not self.blank:
            from ros2.study import score
            found = score.main(self.out)
            for name, v in found["verdicts"].items():
                say(f"  {'成立  ' if v['holds'] else '不成立'}  {name}  "+(f"{v['percent']} {v['interval']}" if "percent" in v else f"{v['numbers_that_differ']} 个不同"))
        files = [f for f in sorted(self.out.rglob("*")) if f.is_file() and f.suffix in (".json", ".npz", ".csv", ".log") and "weights" not in f.parts and "rehearsal" not in f.parts]
        part, prints = self.archive.with_name(self.archive.name+".part"), {}
        with zipfile.ZipFile(part, "w", zipfile.ZIP_STORED) as z:
            for f in files:
                data, name = f.read_bytes(), f.relative_to(self.out).as_posix()
                prints[name] = hashlib.sha256(data).hexdigest()
                z.writestr(name, data)
            z.writestr("manifest.json", json.dumps(prints, indent=1))
        part.replace(self.archive)
        say(f"全部完成。结果包 {self.archive.name}（{self.archive.stat().st_size/1e6:.0f} MB）就在这个文件夹里，不用上传，告诉我一声就行。")

    # ------------------------------------------------------------ helpers

    def launch(self, title, log, begin, count, seed=0, part="test", **options):
        """The nodes and count trials. What is missing afterwards is tried again, twice at most."""
        missing = lambda: [i for i in range(begin, begin+count) if not (log/f"{part}-{i:03d}.npz").exists()]
        log.mkdir(parents=True, exist_ok=True)
        for attempt in range(3):
            if not (todo := missing()):
                return
            say(f"  {title}：还有 {len(todo)} 次")
            command = [shutil.which("ros2") or "ros2", "launch", "act_bringup", "handover.launch.py", f"weights:={Path(self.weights[seed]).as_posix()}", f"log:={log.as_posix()}",
                       f"positions:={self.places[part == 'dev'].as_posix()}", f"part:={part}", f"begin:={begin}", f"count:={count}", f"threads:={self.threads}",
                       f"blank:={str(self.blank).lower()}", *self.picture, *(f"{k}:={v}" for k, v in options.items())]
            tail, told = [], time.time()
            with self.log.open("a", encoding="utf-8") as keep, subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, encoding="utf-8", errors="replace", cwd=self.out) as process:
                for line in process.stdout:
                    keep.write(line)
                    tail = [*tail[-25:], line]
                    if "to go)" in line and time.time()-told > 60:
                        told = time.time()
                        say(f"    {line.rsplit(': ', 1)[-1].strip()}")
        if missing():
            raise SystemExit(f"{title} 没有跑完。重新粘贴一次会接着跑；还不行就把下面的内容发给我。\n{''.join(tail)}")


def plugged():
    """Whether the computer runs on mains power. True where it cannot be told."""
    if not WINDOWS:
        return True
    status = (ctypes.c_ubyte*12)()
    return not ctypes.windll.kernel32.GetSystemPowerStatus(ctypes.byref(status)) or status[0] != 0


def awake():
    """Windows shall not go to sleep while this program runs. The request ends with the program."""
    if WINDOWS:
        ctypes.windll.kernel32.SetThreadExecutionState(0x80000001)


def processor():
    if WINDOWS:
        import winreg
        with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, r"HARDWARE\DESCRIPTION\System\CentralProcessor\0") as key:
            return winreg.QueryValueEx(key, "ProcessorNameString")[0].strip()
    names = [line.split(":")[1].strip() for line in Path("/proc/cpuinfo").read_text().splitlines() if line.startswith("model name")]
    return names[0] if names else platform.processor()


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--small", action="store_true")
    p.add_argument("--blank", action="store_true")
    p.add_argument("--test", action="store_true")
    p.add_argument("--inside", action="store_true", help=argparse.SUPPRESS)
    a = p.parse_args()
    if a.inside and a.test:
        raise SystemExit(subprocess.run([sys.executable, "-m", "unittest", "-v", "ros2.study.test_nodes"], cwd=ROOT).returncode)
    elif a.inside:
        awake()
        Experiment(a.small, a.blank).run()
    else:
        bootstrap()
