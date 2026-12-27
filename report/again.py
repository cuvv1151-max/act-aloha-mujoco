"""The network of the archive acts again on this computer, with or without a GPU, at the locked positions.

    python -m report.again PACKAGE          # the unpacked archive; about 15 minutes on two CPU cores; writes results/again.json
    python -m report.again PACKAGE 20       # only the first 20 positions; writes nothing

Here nothing comes from the server's record: this computer draws the pictures, runs the network and simulates.
"""
import json
import os
import sys
from pathlib import Path

import numpy as np
import torch

from act.demos import POSITIONS, ROOT
from act.evaluate import crew, rollout
from act.train import load

NAME, BATCH = "standard-0", 50


def compare(record, mine, tests):
    """Success on the server and here, and at how many positions the two differ."""
    out = {}
    for part, rows in (("test", slice(0, tests)), ("outside", slice(tests, None))):
        for name, wins in (("success", lambda s: (s == 4).any(1)), ("held_at_the_end", lambda s: s[:, -1] == 4)):
            server, here = wins(record["stages"][rows]), wins(mine["stages"][rows])
            if len(server):
                out.setdefault(part, {})[name] = dict(server=round(100*float(server.mean()), 2), here=round(100*float(here.mean()), 2),
                                                      positions=len(server), differ=int((server != here).sum()))
    return out


def main(package, many=None):
    package = Path(package)
    with np.load(package/"records"/f"{NAME}.npz") as f:
        record = {k: f[k][:many] for k in f.files}
    weights, = (package/"runs"/NAME).glob("step*.pt")
    model, parts = load(weights, "cuda" if torch.cuda.is_available() else "cpu"), []
    with crew(os.cpu_count()) as pool:
        for k in range(0, len(record["cubes"]), BATCH):
            parts.append(rollout(model, [tuple(c) for c in record["cubes"][k:k+BATCH]], model.config.chunk, pool, batch=10))
            print(f"{min(k+BATCH, len(record['cubes']))} positions done", flush=True)
    mine = {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}
    return record, mine, compare(record, mine, len(json.loads(POSITIONS.read_text())["test"]))


if __name__ == "__main__":
    if len(sys.argv) not in (2, 3):
        raise SystemExit(__doc__)
    found = main(sys.argv[1], int(sys.argv[2]) if len(sys.argv) == 3 else None)[2]
    print(json.dumps(found, indent=1))
    if len(sys.argv) == 2:
        (ROOT/"results"/"again.json").write_text(json.dumps(found, indent=1)+"\n", encoding="utf-8")
