"""The whole experiment on a rented GPU server (plan.md). server.sh prepares the machine and starts this.

    python -m act.server            # check, demonstrations, trial training, nine policies, tests, one archive
    python -m act.server --small    # the same chain with a tiny network and few trials: a rehearsal without a GPU

Finished steps are skipped and a stopped training goes on from its last save, so the same command can be given again.
"""
import csv
import json
import os
import platform
import shutil
import subprocess
import sys
import time
import urllib.request
import zipfile
from collections import Counter
from hashlib import sha256
from http.client import HTTPException
from pathlib import Path

import numpy as np
import torch

from . import demos, evaluate, lock, score
from .cell import HEIGHT, WIDTH
from .demos import ROOT
from .train import WEIGHTS, changed, load, settle, train

STEPS, MORE = (10000, 20000, 40000), 80000                   # the trial training; MORE only if the last of STEPS wins
SLACK, TRIAL_SEED = 2., 100                                  # the rule for its result
CHANGES = {"standard": {}, "chunk10": dict(chunk=10), "nocvae": dict(cvae=0)}
LABEL = {"standard": "标准 ACT", "chunk10": "一次 10 步", "nocvae": "去掉 CVAE", "standard25": "标准 ACT，每 25 步重新看",
         "trial": "试训练", "nearest": "照搬最近的示范", "script": "脚本（知道方块位置）"}
TIMM = "694f673df6520a3158624e8a89af086f59923ee4cd7436fe5bc3bc71d295ad81"
SOURCES = {"https://download.pytorch.org/models/resnet18-f37072fd.pth": "f37072fd",
           "https://hf-mirror.com/timm/resnet18.tv_in1k/resolve/main/model.safetensors": TIMM,
           "https://huggingface.co/timm/resnet18.tv_in1k/resolve/main/model.safetensors": TIMM}


def say(text):
    print(time.strftime("%H:%M"), text, flush=True)


def cores():
    """CPUs that this container may use. The host shows more."""
    count = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else os.cpu_count()
    for quota, period in (("cpu.max", None), ("cpu/cpu.cfs_quota_us", "cpu/cpu.cfs_period_us")):
        try:
            text = Path("/sys/fs/cgroup", quota).read_text().split()
            a, b = text if period is None else (text[0], Path("/sys/fs/cgroup", period).read_text())
            if a != "max" and int(a) > 0:
                count = min(count, max(1, int(a)//int(b)))
        except (OSError, ValueError):
            pass
    return count


def digest(path):
    h = sha256()
    with open(path, "rb") as f:
        while block := f.read(1 << 22):
            h.update(block)
    return h.hexdigest()


def write(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    part = path.with_name(path.name+".part")
    part.write_text(json.dumps(data, indent=2, ensure_ascii=False)+"\n", encoding="utf-8")
    part.replace(path)


def fetch(target=WEIGHTS, sources=SOURCES):
    """The ImageNet weights of the ResNet18, checked by their SHA-256."""
    if target.exists() and any(digest(target).startswith(s) for s in sources.values()):
        return
    target.parent.mkdir(parents=True, exist_ok=True)
    for source, mark in sources.items():
        say(f"下载 ResNet18 预训练权重（约 45 MB）：{source}")
        try:
            with urllib.request.urlopen(source, timeout=60) as r:
                data = r.read()
            if sha256(data).hexdigest().startswith(mark):
                target.write_bytes(data)
                return
            say("  内容不对，换下一个地址")
        except (OSError, HTTPException) as problem:
            say(f"  失败：{problem!r}")
    raise SystemExit("预训练权重没有下载成功。重新粘贴一次命令；还不行就把上面的内容发给我。")


class Experiment:
    def __init__(self, small=False):
        self.small, self.base = small, ROOT/"rehearsal" if small else ROOT
        self.positions, self.picture = json.loads(demos.POSITIONS.read_text()), (HEIGHT, WIDTH)
        self.network, self.choices, self.more, self.archive = {}, STEPS, MORE, ROOT.parent/"act_results.zip"
        if small:
            for part, n in dict(train=8, val=2, dev=4, test=6, outside=4).items():
                self.positions[part] = self.positions[part][:n]
            self.picture, self.choices, self.more, self.archive = (60, 80, 256), (100, 200), 300, self.base/"act_results.zip"
            self.network = dict(width=32, hidden=64, encoder=1, height=60, image_width=80)
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.crew = lambda: evaluate.crew(max(1, min(cores(), 24)), self.picture)

    # ------------------------------------------------------------ the steps

    def run(self):
        say("1/6 检查")
        self.check()
        say(f"2/6 生成示范：{len(self.positions['train'])} 段训练，{len(self.positions['val'])} 段验证")
        demos.make(cores(), self.base/"data"/"demos", self.positions, self.picture, lambda done, count: say(f"  {done}/{count} 段"))
        self.dry_run()
        say(f"3/6 试训练一个标准 ACT，在 {len(self.positions['dev'])} 个开发位置上选训练步数")
        steps = self.choose()
        say(f"4/6 正式训练 9 个模型，每个 {steps:,} 步，三个一批")
        for k, seed in enumerate(score.SEEDS, 1):
            self.train([(f"{s}-{seed}", seed, change, steps, ()) for s, change in CHANGES.items()], f"第 {k} 批，共 3 批", 3-k)
        say(f"5/6 测试：每个模型 {len(self.positions['test'])} 个锁定位置，另加 {len(self.positions['outside'])} 个训练范围外的位置")
        self.test(steps)
        say("6/6 打包")
        self.pack(steps)
        size = self.archive.stat().st_size/1e6
        say(f"全部完成。结果包：{self.archive}（{size:.0f} MB，SHA-256 前 8 位 {digest(self.archive)[:8]}）")
        say("请先把它下载到电脑，确认大小一致，再关机。")

    def check(self):
        if changed := lock.check():
            raise SystemExit(f"这些文件和锁定时不一致，先不要跑，把这行发给我：{', '.join(changed)}")
        free = shutil.disk_usage(self.base if self.base.exists() else ROOT).free/1e9
        import mujoco
        commit = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, cwd=ROOT).stdout.strip()
        machine = dict(gpu=torch.cuda.get_device_name(0) if self.device == "cuda" else None, cores=cores(), python=platform.python_version(),
                       torch=torch.__version__, mujoco=mujoco.__version__, renderer=os.environ.get("MUJOCO_GL"), commit=commit)
        say(f"  {machine['gpu'] or '没有显卡'}，{machine['cores']} 核，剩余磁盘 {free:.0f} GB，torch {machine['torch']}，渲染 {machine['renderer']}")
        if not self.small:
            if self.device != "cuda":
                raise SystemExit("没有找到显卡。请用带 GPU 的方式开机。")
            if free < 15:
                raise SystemExit("磁盘不够 15 GB。请把仓库放在 /root/autodl-tmp 下面。")
            fetch()
        write(self.base/"runs"/"machine.json", machine)

    def dry_run(self):
        """Four steps of training with a stop in between, and two trials: a problem shows now and not in an hour."""
        if (self.base/"runs"/"trial").exists():
            return
        start, place = time.time(), self.base/"runs"/"dry"
        shutil.rmtree(place, ignore_errors=True)
        config = changed([f"{k}={v}" for k, v in self.network.items()])
        for steps in (2, 4):
            train(place, config, 1, steps, folder=self.base/"data"/"demos", prepare=settle if self.small else None)
        with self.crew() as pool:
            record = evaluate.rollout(load(place/"step4.pt", self.device), self.positions["dev"][:2], 100, pool)
            again = evaluate.play(record["actions"], self.positions["dev"][:2], pool)
        if (again["stages"] != record["stages"]).any():
            raise SystemExit("同样的动作重放出了不同的结果，先不要跑，把这行发给我。")
        shutil.rmtree(place)
        torch.cuda.empty_cache()
        say(f"  试跑通过（{time.time()-start:.0f} 秒）")

    def choose(self):
        """The smallest number of steps within SLACK points of the best on the development positions.
        Counted is a cube that the left hand still holds at the end: early on, many trials end with a mere touch.
        If that is the largest number, the policy may still be improving, and the trial goes on to MORE steps."""
        home, target = self.base/"runs", self.base/"runs"/"steps.json"
        if not target.exists():
            found, touched = {}, {}
            for choices in (self.choices, (self.more,)):
                self.train([("trial", TRIAL_SEED, {}, choices[-1], choices[:-1])], "标准 ACT")
                with self.crew() as pool:
                    for steps in choices:
                        record = self.record(f"trial-{steps}", home/"trial"/f"step{steps}.pt", self.positions["dev"], 100, pool)
                        touched[steps], found[steps] = (round(100*x.mean(), 2) for x in score.outcome(record["stages"]))
                        say(f"  训练 {steps:,} 步：开发位置成功 {touched[steps]:.0f}%，最后仍拿着 {found[steps]:.0f}%")
                if pick(found) < choices[-1] or choices[-1] == self.more:
                    break
                say(f"  到 {choices[-1]:,} 步还在明显提高，加训到 {self.more:,} 步再比")
            (home/"trial"/"last.pt").unlink(missing_ok=True)
            write(target, dict(success=touched, held_at_the_end=found, chosen=pick(found)))
        chosen = json.loads(target.read_text())["chosen"]
        say(f"  选定 {chosen:,} 步")
        return chosen

    def test(self, steps):
        cubes = self.positions["test"]+self.positions["outside"]
        with self.crew() as pool:
            for name, make in (("script", lambda: evaluate.scripted(cubes, pool)),
                               ("nearest", lambda: evaluate.nearest(cubes, self.positions["train"], pool))):
                target = self.base/"records"/f"{name}.npz"
                if not target.exists():
                    evaluate.store(target, cubes, make())
                self.tell(name, target)
            for seed in score.SEEDS:
                for setting, change in CHANGES.items():
                    policy = self.base/"runs"/f"{setting}-{seed}"/f"step{steps}.pt"
                    self.record(f"{setting}-{seed}", policy, cubes, change.get("chunk", 100), pool)
                    if setting == "standard":
                        self.record(f"standard25-{seed}", policy, cubes, 25, pool)

    # ------------------------------------------------------------ helpers

    def record(self, name, policy, cubes, execute, pool):
        target = self.base/"records"/f"{name}.npz"
        if not target.exists():
            evaluate.store(target, cubes, evaluate.rollout(load(policy, self.device), cubes, execute, pool))
        if not name.startswith("trial"):
            self.tell(name, target)
        with np.load(target) as f:
            return {k: f[k] for k in f.files}

    def tell(self, name, target):
        with np.load(target) as f:
            (won, end), n = score.outcome(f["stages"]), len(self.positions["test"])
        setting, _, seed = name.partition("-")
        say(f"  {LABEL[setting]}{f'，种子 {seed}' if seed else ''}：测试位置成功 {100*won[:n].mean():.1f}%（最后仍拿着 {100*end[:n].mean():.1f}%），"
            f"范围外 {100*won[n:].mean():.1f}%（{100*end[n:].mean():.1f}%）")

    def train(self, runs, title, later=0):
        """Several trainings side by side. One that breaks is started again from its last save, twice at most.
        later: how many batches of the same size follow, for the time that is shown."""
        home, live, broken, told = self.base/"runs", {}, Counter(), 0.
        todo = [r for r in runs if not (home/r[0]/f"step{r[3]}.pt").exists()]
        if len(todo) < len(runs):
            say(f"  {title}：{len(runs)-len(todo)} 个已经训练好")
        env = dict(os.environ, OMP_NUM_THREADS=str(min(4, max(1, cores()//max(1, len(todo))))))
        try:
            while todo or live:
                for name, seed, change, steps, keep in todo:
                    (home/name).mkdir(parents=True, exist_ok=True)
                    command = [sys.executable, "-m", "act.train", str(home/name), "--seed", str(seed), "--steps", str(steps), "--keep", *map(str, keep),
                               "--demos", str(self.base/"data"/"demos"), "--set", *(f"{k}={v}" for k, v in {**self.network, **change}.items())]
                    with (home/name/"out.txt").open("a") as out:
                        live[name] = subprocess.Popen(command+["--scratch"]*self.small, stdout=out, stderr=subprocess.STDOUT, cwd=ROOT, env=env)
                todo = []
                time.sleep(1 if self.small else 5)
                for run in runs:
                    process = live.get(run[0])
                    if process is None or process.poll() is None:
                        continue
                    del live[run[0]]
                    if process.returncode == 0:
                        if run[0] != "trial":                       # the trial may go on from there
                            (home/run[0]/"last.pt").unlink(missing_ok=True)
                        continue
                    broken[run[0]] += 1
                    tail = "\n".join((home/run[0]/"out.txt").read_text().splitlines()[-12:])
                    say(f"  {run[0]} 停了，最后的输出：\n{tail}")
                    if broken[run[0]] > 2:
                        raise SystemExit("同一个训练停了三次。请把上面的内容发给我，先关机也可以，进度都在。")
                    todo.append(run)
                if time.time()-told > (10 if self.small else 60):
                    told = time.time()
                    if text := self.progress(runs, live, later):
                        say(f"  {title}：{text}")
        finally:                                                    # nothing is left behind when this program stops
            for process in live.values():
                process.terminate()

    def progress(self, runs, live, later):
        parts, left, whole = [], 0., 0.
        for name, seed, change, steps, keep in runs:
            step, pace, l1 = 0, 0., ""
            try:
                with (self.base/"runs"/name/"log.csv").open() as f:
                    *_, line = csv.DictReader(f)
                step, pace, l1 = int(line["step"]), float(line["seconds_per_step"]), line["l1"]
            except (OSError, ValueError, KeyError, TypeError):
                pass
            if name in live:
                left, whole = max(left, (steps-step)*pace), max(whole, steps*pace)
            parts.append(f"{LABEL[name.split('-')[0]]} {step:,}/{steps:,} 步"+(f"（误差 {float(l1):.3f}，每步 {pace:.3f} 秒）" if l1 else "（正在启动）"))
        rest = f"；这一批还要约 {max(1, round(left/60))} 分钟"+(f"，全部训练还要约 {(left+later*whole)/3600:.1f} 小时" if later else "")
        return "；".join(parts)+rest*(left > 0)

    def pack(self, steps):
        if self.archive.exists():
            return
        runs, files = self.base/"runs", {}
        for f in [runs/"machine.json", runs/"steps.json", *runs.glob("*/log.csv"), *runs.glob("*/out.txt"), *(self.base/"records").glob("*.npz"),
                  runs/"standard-0"/f"step{steps}.pt", self.base/"data"/"demos"/"train_00.npz"]:
            files[f.relative_to(self.base).as_posix()] = f
        if (ROOT/"server.log").exists():
            files["server.log"] = ROOT/"server.log"
        part = self.archive.with_name(self.archive.name+".part")
        with zipfile.ZipFile(part, "w", zipfile.ZIP_DEFLATED, compresslevel=1) as z:
            prints = {}
            for name, f in files.items():
                data = f.read_bytes()
                prints[name] = sha256(data).hexdigest()
                z.writestr(name, data)
            z.writestr("manifest.json", json.dumps(prints, indent=1))
        part.replace(self.archive)


def pick(found, slack=SLACK):
    """found: {steps: percent}. The smallest number of steps within slack points of the best."""
    return min(int(s) for s, percent in found.items() if percent >= max(found.values())-slack)


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    Experiment(small="--small" in sys.argv[1:]).run()
