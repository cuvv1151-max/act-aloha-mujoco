"""Fingerprints of everything that decides the results.   python -m ros2.study.lock [--write]"""
import json
import sys
from hashlib import sha256

from . import HERE, ROOT

STORE = HERE/"lock.json"


def files():
    ros = HERE.parent
    found = [*(ros/"src").rglob("*.py"), *(ros/"src").rglob("package.xml"), *(ros/"src").rglob("setup.cfg"),
             *(HERE/name for name in ("__init__.py", "late.py", "same.py", "score.py", "run.py", "lock.py", "positions.json")),
             ros/"plan.md", ros/"environment.yml", ros/"install.py"]
    return sorted(f.relative_to(ROOT).as_posix() for f in found if "build" not in f.parts and "install" not in f.parts)


def digest(name):
    return sha256((ROOT/name).read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def check():
    """Names of files that are not as locked."""
    stored = json.loads(STORE.read_text())["files"]
    return sorted(name for name in {*stored, *files()} if not (ROOT/name).exists() or stored.get(name) != digest(name))


if __name__ == "__main__":
    if sys.argv[1:] == ["--write"]:
        STORE.write_text(json.dumps(dict(files={name: digest(name) for name in files()}), indent=1)+"\n", encoding="utf-8")
    changed = check()
    print("changed: "+", ".join(changed) if changed else "All files are as locked")
    raise SystemExit(bool(changed))
