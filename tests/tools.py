"""Small demonstrations and networks for the tests."""
import atexit
import shutil
import tempfile
import unittest
from functools import lru_cache
from pathlib import Path

import numpy as np

from act import demos
from act.cell import Cell
from act.model import Config

PICTURE = 60, 80, 256                         # height, width and a small shadow map: three times as fast
TINY = Config(chunk=20, width=32, hidden=64, encoder=1, height=60, image_width=80)


@lru_cache(None)
def can_draw():
    try:
        cell = Cell(*PICTURE)
        cell.reset((.1, .5))
        cell.image()
        cell.close()
        return True
    except Exception as problem:             # noqa: BLE001 - each platform fails in its own way
        print("No rendering here:", type(problem).__name__)
        return False


draws = unittest.skipUnless(can_draw(), "needs a renderer")


@lru_cache(None)
def folder(train=1, val=1):
    """A folder with recorded demonstrations at PICTURE size."""
    path = Path(tempfile.mkdtemp())
    atexit.register(shutil.rmtree, path, ignore_errors=True)
    cubes = np.random.default_rng(3).uniform((0, .4), (.2, .6), (train+val, 2)).round(4)
    cell = Cell(*PICTURE)
    for cube, file in demos.jobs(dict(train=cubes[:train], val=cubes[train:]), path):
        demos.record(cell, cube, file)
    cell.close()
    return path
