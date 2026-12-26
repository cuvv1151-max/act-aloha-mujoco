"""The cube positions, and the fingerprints of all that decides a result. Both are fixed before the first training.

    python -m act.lock draw      # results/positions.json, once
    python -m act.lock write     # results/lock.json, once
    python -m act.lock           # compares the files with the lock; the server does this before it starts
"""
import hashlib
import json
import sys

import numpy as np

from .demos import POSITIONS, ROOT

LOCK = ROOT/"results"/"lock.json"
SQUARE, MARGIN = ((0, .4), (.2, .6)), .04     # where demonstrations have the cube, in metres, and how far outside is tested
COUNTS = dict(train=50, val=10, dev=100, test=500, outside=200)
LOCKED = ["act/*.py", "assets/*", "plan.md", "server.sh", "results/positions.json"]


def draw(seed=20261226):
    rng, (low, high) = np.random.default_rng(seed), np.array(SQUARE)
    out = {}
    for part, count in COUNTS.items():
        rows, wide = [], MARGIN if part == "outside" else 0
        while len(rows) < count:
            p = np.round(rng.uniform(low-wide, high+wide), 4)
            if part != "outside" or not ((low <= p) & (p <= high)).all():
                rows.append(p.tolist())
        out[part] = rows
    return out


def prints():
    """SHA-256 of every locked file. Line ends do not count, so that a copy made on Windows is the same file."""
    files = sorted({f for pattern in LOCKED for f in ROOT.glob(pattern) if f.is_file()})
    text = (".py", ".md", ".sh", ".json", ".xml", "")
    read = lambda f: f.read_bytes().replace(b"\r\n", b"\n") if f.suffix in text else f.read_bytes()
    return {f.relative_to(ROOT).as_posix(): hashlib.sha256(read(f)).hexdigest() for f in files}


def check():
    locked, now = json.loads(LOCK.read_text())["files"], prints()
    return sorted(k for k in locked.keys() | now.keys() if locked.get(k) != now.get(k))


def once(path, data):
    if path.exists():
        raise SystemExit(f"{path.name} exists and stays as it is")
    path.write_text(json.dumps(data, indent=1)+"\n", encoding="utf-8", newline="\n")


if __name__ == "__main__":
    command = sys.argv[1] if len(sys.argv) > 1 else "check"
    if command == "draw":
        once(POSITIONS, draw())
    elif command == "write":
        once(LOCK, dict(files=prints()))
    elif changed := check():
        raise SystemExit(f"Changed since the lock: {', '.join(changed)}")
    else:
        print("All files are as locked")
