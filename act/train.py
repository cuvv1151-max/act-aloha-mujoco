"""Train one ACT policy on the recorded demonstrations.

    python -m act.train runs/standard-0 --seed 0 --steps 20000 [--keep 10000] [--set chunk=10 cvae=0]

RUN/log.csv gains a line every 100 steps and RUN/last.pt is replaced every 2000. A run that was stopped goes on from
there. All that is drawn at random in a step depends only on the seed and the step's number, so it ends where a run
without a stop ends.

Batch size, learning rate and weight decay are those of the authors' code (https://github.com/tonyzhaozh/act).
"""
import argparse
import csv
import hashlib
import io
import time
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, fields
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from .cell import GRAIN, STEPS
from .demos import DATA, ROOT
from .model import ACT, Config, FrozenNorm

BATCH, RATE, DECAY = 8, 1e-5, 1e-4
WEIGHTS = ROOT/"data"/"resnet18.pth"          # ImageNet weights of torchvision, fetched by act.server
LINE, CHECK, SAVE = 100, 1000, 2000           # steps between two lines of the log, two validations and two saves


class Demos:
    """The recorded episodes of one part, "train" or "val". The images stay compressed until they are needed."""

    def __init__(self, folder, part):
        joints, actions, self.png, self.ends = [], [], [], []
        for file in sorted(Path(folder).glob(f"{part}_??.npz")):
            with np.load(file) as f:
                joints.append(f["joints"])
                actions.append(f["actions"])
                self.png.append(f["png"].tobytes())
                self.ends.append(np.r_[0, f["ends"]])
        if not joints:
            raise SystemExit(f"No demonstrations in {folder}. Run python -m act.demos make")
        self.joints, self.actions = np.stack(joints), (np.stack(actions)*GRAIN).astype(np.float32)

    def __len__(self):
        return len(self.png)

    def image(self, episode, step):
        a, b = self.ends[episode][step:step+2]
        return np.asarray(Image.open(io.BytesIO(self.png[episode][a:b])))

    def batch(self, picks, chunk):
        """Images, joints and the next actions at (episode, step) pairs. skip marks what lies after the end."""
        image = np.stack([self.image(e, t) for e, t in picks])
        actions, skip = np.zeros((len(picks), chunk, 14), np.float32), np.ones((len(picks), chunk), bool)
        for i, (e, t) in enumerate(picks):
            ahead = self.actions[e, t:t+chunk]
            actions[i, :len(ahead)], skip[i, :len(ahead)] = ahead, False
        joints = np.stack([self.joints[e, t] for e, t in picks])
        return [torch.from_numpy(x) for x in (image, joints, actions, skip)]

    def scales(self):
        """Mean and spread of the joints and of the actions, as in the authors' code (spread at least 0.01)."""
        out = {}
        for name in ("joints", "actions"):
            x = getattr(self, name).reshape(-1, 14).astype(np.float64)
            out |= {f"{name}_mean": x.mean(0), f"{name}_std": x.std(0).clip(.01)}
        return {k: torch.tensor(v, dtype=torch.float32) for k, v in out.items()}


def picks(seed, step, episodes, size):
    """The (episode, step) pairs of one batch: different episodes, any step."""
    rng = np.random.default_rng((seed, step))
    return list(zip(rng.permutation(episodes)[:size] if episodes >= size else rng.integers(episodes, size=size),
                    rng.integers(STEPS, size=size)))


def ahead(make, steps, threads=4, depth=8):
    """make(step) for every step, prepared by a few threads while the network is busy."""
    with ThreadPoolExecutor(threads) as pool:
        queue, steps = deque(), iter(steps)
        for step in steps:
            queue.append((step, pool.submit(make, step)))
            if len(queue) == depth:
                break
        while queue:
            step, job = queue.popleft()
            yield step, job.result()
            following = next(steps, None)
            if following is not None:
                queue.append((following, pool.submit(make, following)))


def imagenet(path=WEIGHTS):
    """torchvision's resnet18-f37072fd.pth, or timm's copy of the same weights in the safetensors format."""
    path = Path(path)
    if path.read_bytes()[:2] == b"PK" or hashlib.sha256(path.read_bytes()).hexdigest().startswith("f37072fd"):
        return torch.load(path, map_location="cpu", weights_only=True)
    from safetensors.torch import load_file
    return load_file(path)


def write(path, data):
    part = Path(f"{path}.part")
    torch.save(data, part)
    part.replace(path)


def save(path, model, seed, step, **more):
    write(path, dict(model={k: v.detach().cpu().clone() for k, v in model.state_dict().items()},
                     config=asdict(model.config), seed=seed, step=step, **more))


def load(path, device="cpu"):
    """A trained policy, ready to act."""
    data = torch.load(path, map_location="cpu", weights_only=True)
    model = ACT(Config(**data["config"]))
    model.load_state_dict(data["model"])
    return model.to(device).eval()


def train(run, config, seed, steps, keep=(), folder=DATA, weights=WEIGHTS, batch=BATCH, rate=RATE, stop=None, prepare=None):
    """stop ends the run early, as if it had been interrupted. prepare(model, demos) replaces the ImageNet weights."""
    run, cuda = Path(run), torch.cuda.is_available()
    run.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if cuda else "cpu")
    demos, held = Demos(folder, "train"), Demos(folder, "val")
    torch.manual_seed(seed)
    model = ACT(config)
    if prepare:
        prepare(model, demos)
    else:
        model.eye.load_imagenet(imagenet(weights))
    if model.load_state_dict(demos.scales(), strict=False).unexpected_keys:
        raise RuntimeError("The scales of the joints and actions have no place in the network")
    model.to(device)
    if cuda:
        model.eye.to(memory_format=torch.channels_last)
        torch.backends.cudnn.benchmark = True
    optimiser = torch.optim.AdamW(model.parameters(), rate, weight_decay=DECAY, fused=cuda)
    done, lines, log = 0, [], run/"log.csv"
    if (run/"last.pt").exists():
        state = torch.load(run/"last.pt", map_location="cpu", weights_only=True)
        if (state["config"], state["seed"]) != (asdict(config), seed):
            raise SystemExit(f"{run} holds a run with other settings")
        model.load_state_dict(state["model"])
        optimiser.load_state_dict(state["optimiser"])
        done = state["step"]
        with log.open() as f:
            lines = [line for line in csv.reader(f) if line[0] == "step" or int(line[0]) <= done]
        print(f"Goes on from step {done}", flush=True)
    with log.open("w", newline="") as f:
        csv.writer(f).writerows(lines or [["step", "l1", "kl", "val_l1", "seconds_per_step"]])

    def send(tensors):
        return [t.pin_memory().to(device, non_blocking=True) if cuda else t for t in tensors]

    def check():
        """L1 distance on the held-out demonstrations with the latent at zero, as when the policy runs."""
        model.eval()
        spots, total = [(e, t) for e in range(len(held)) for t in range(0, STEPS, STEPS//8)], 0.
        with torch.no_grad(), torch.autocast(device.type, torch.bfloat16, enabled=cuda):
            for i in range(0, len(spots), 16):
                image, joints, actions, skip = send(held.batch(spots[i:i+16], config.chunk))
                total += float(((model(image, joints)[0]-model.scale(actions)).abs()*~skip[..., None]).mean((1, 2)).sum())
        model.train()
        return total/len(spots)

    model.train()
    sums, since = torch.zeros(2, device=device), time.time()
    make = lambda step: demos.batch(picks(seed, step, len(demos), batch), config.chunk)
    for step, tensors in ahead(make, range(done+1, steps+1)):
        torch.manual_seed(seed*1_000_003+step)                      # dropout and the latent's noise
        with torch.autocast(device.type, torch.bfloat16, enabled=cuda):
            loss, l1, kl = model.loss(*send(tensors))
        optimiser.zero_grad(set_to_none=True)
        loss.backward()
        optimiser.step()
        sums += torch.stack([l1.detach().float(), kl.detach().float()])
        if step % LINE == 0:
            l1, kl = (sums/LINE).tolist()
            pace, sums = (time.time()-since)/LINE, torch.zeros_like(sums)
            if l1 != l1:
                raise SystemExit(f"The loss is not a number at step {step}")
            with log.open("a", newline="") as f:
                csv.writer(f).writerow([step, f"{l1:.5f}", f"{kl:.5f}", f"{check():.5f}" if step % CHECK == 0 else "", f"{pace:.4f}"])
            since = time.time()
        if step in keep or step == steps:
            save(run/f"step{step}.pt", model, seed, step)
        if step % SAVE == 0 or step == steps:
            save(run/"last.pt", model, seed, step, optimiser=optimiser.state_dict())
            since = time.time()
        if step == stop:
            return model
    return model.eval()


def settle(model, demos, size=8):
    """Without ImageNet weights: give the fixed normalisations the statistics of a first batch of images."""
    x = demos.batch(picks(0, 0, len(demos), size), 1)[0].permute(0, 3, 1, 2).float()/255
    x, hooks = (x-model.colour_mean)/model.colour_std, []

    def measure(norm, args):
        norm.running_mean.copy_(args[0].mean((0, 2, 3)))
        norm.running_var.copy_(args[0].var((0, 2, 3)))
    for m in model.eye.modules():
        if isinstance(m, FrozenNorm):
            hooks.append(m.register_forward_pre_hook(measure))
    with torch.no_grad():
        model.eye(x)
    for h in hooks:
        h.remove()


def changed(words):
    """Config with the given fields, as in chunk=10 cvae=0."""
    kinds = {f.name: type(f.default) for f in fields(Config)}
    pairs = (w.split("=") for w in words)
    return Config(**{k: bool(int(v)) if kinds[k] is bool else kinds[k](v) for k, v in pairs})


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("run", type=Path)
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--steps", type=int, required=True)
    p.add_argument("--keep", type=int, nargs="*", default=[], help="also save the network after these steps")
    p.add_argument("--set", nargs="*", default=[], metavar="FIELD=VALUE", help="fields of act.model.Config")
    p.add_argument("--demos", type=Path, default=DATA)
    p.add_argument("--scratch", action="store_true", help="start the ResNet18 from random instead of ImageNet weights")
    p.add_argument("--rate", type=float, default=RATE)
    a = p.parse_args()
    train(a.run, changed(a.set), a.seed, a.steps, a.keep, a.demos, rate=a.rate, prepare=settle if a.scratch else None)
