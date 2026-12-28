"""Two animations from the archive of the ROS 2 experiment.

    python -m report.film_ros2 ros2_results.zip

docs/ros2.gif: the first trial in real time: the arms, what the policy sees, and when the network was computing.
docs/ros2-late.gif: plans that come 0.5 s late, at the first test position where the two ways to join them end differently.
"""
import csv
import io
import sys
import zipfile
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from act.cell import FPS, Cell
from report.film import EVERY, SIZE, camera

DOCS = Path(__file__).resolve().parent.parent/"docs"
STRIP, LEFT, BLUE, GREY = 46, 118, (42, 111, 187), (190, 190, 190)


def save(frames, path):
    palette = frames[len(frames)//2].quantize(96)
    frames = [f.quantize(palette=palette, dither=Image.Dither.NONE) for f in frames]
    frames[0].save(path, save_all=True, append_images=frames[1:], duration=[1000*EVERY//FPS]*(len(frames)-1)+[1500], loop=0)
    print(f"{path.name}: {len(frames)} frames, {path.stat().st_size/1e6:.1f} MB")


def live(record, busy, path, seconds=9.):
    cell, view, frames, font = Cell(*SIZE), camera(), [], ImageFont.load_default(15)
    cell.reset(tuple(record["cube"]))
    width = 2*SIZE[1]+4
    x = lambda t: LEFT+t/seconds*(width-LEFT-12)
    for k in range(0, int(seconds*FPS)+1, EVERY):
        picture = Image.new("RGB", (width, SIZE[0]+STRIP), "white")
        picture.paste(Image.fromarray(cell.image(view)), (0, 0))
        picture.paste(Image.fromarray(cell.image()), (SIZE[1]+4, 0))
        draw = ImageDraw.Draw(picture)
        draw.text((10, 8), f"{k/FPS:.1f} s", "white", font)
        draw.text((SIZE[1]+14, 8), "camera of the policy", "white", font)
        for row, text in ((4, "arms"), (24, "network")):
            draw.text((10, SIZE[0]+row), text, "black", font)
        draw.rectangle([x(0), SIZE[0]+8, x(k/FPS), SIZE[0]+20], GREY)
        for a, b in busy:
            if a < k/FPS:
                draw.rectangle([x(a), SIZE[0]+28, x(min(b, k/FPS)), SIZE[0]+40], BLUE)
        frames.append(picture)
        for a in record["actions"][k:k+EVERY]:
            cell.step(a)
    cell.close()
    save(frames, path)


def late(sides, delay, path):
    """sides: (title, record of a block, number in the block) for the left and the right half."""
    view, font, cells = camera(), ImageFont.load_default(15), []
    for _, record, i in sides:
        cells.append(Cell(*SIZE))
        cells[-1].reset(tuple(record["cubes"][i]))
    frames = []
    for k in range(0, max(r["actions"].shape[1] for _, r, _ in sides)+1, EVERY):
        picture = Image.new("RGB", (2*SIZE[1]+4, SIZE[0]), "white")
        draw = ImageDraw.Draw(picture)
        for n, ((title, record, i), cell) in enumerate(zip(sides, cells)):
            left = n*(SIZE[1]+4)
            picture.paste(Image.fromarray(cell.image(view)), (left, 0))
            draw.text((left+10, 8), title, "white", font)
            if any(0 <= k-(look+delay) < FPS//2 for look in record["looks"][1:]):
                draw.text((left+10, 30), "new plan", (255, 200, 60), font)
            for a in record["actions"][i, k:k+EVERY]:
                cell.step(a)
        draw.text((SIZE[1]-52, 8), f"{k/FPS:.1f} s", "white", font)
        frames.append(picture)
    for cell in cells:
        cell.close()
    save(frames, path)


def main(archive):
    with zipfile.ZipFile(archive) as z:
        def read(name):
            with np.load(io.BytesIO(z.read(name))) as f:
                return {k: f[k] for k in f.files}
        record = read("live/ahead-0/test-000.npz")
        start = record["when"][0]
        busy = [((int(began)-start)/1e9, (int(ended)-start)/1e9) for name, _, _, _, _, _, began, ended, _ in csv.reader(io.StringIO(z.read("live/ahead-0/looks.csv").decode())) if name == "test-000"]
        ahead, rewind = (read(f"late/standard-0/{way}-25-000.npz") for way in ("ahead", "rewind"))
    live(record, busy, DOCS/"ros2.gif")
    won = [(r["stages"] == 4).any(1) for r in (ahead, rewind)]
    i = int(np.flatnonzero(won[0] != won[1])[0])
    print(f"seed 0, position {i}: ahead {'succeeds' if won[0][i] else 'fails'}, rewind {'succeeds' if won[1][i] else 'fails'}")
    late((("skips the steps already made", ahead, i), ("starts every plan over", rewind, i)), 25, DOCS/"ros2-late.gif")


if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit(__doc__)
    main(sys.argv[1])
