"""An episode as an animation: a side view and, beside it, the picture that the policy gets.

    python -m report.film script 0.14 0.47 docs/script.gif          # the script, with the cube at x y
    python -m report.film records/standard-0.npz 17 docs/fail.gif   # trial 17 of a record, played again
    python -m report.film model.pt 0.14 0.47 mine.gif               # a trained policy, acting now on this computer
"""
import sys
from pathlib import Path

import mujoco
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from act.cell import FPS, Cell
from act.demos import script
from act.evaluate import crew, rollout
from act.train import load

SIZE, EVERY = (300, 400), 5                   # pixels of one view; every fifth step gives 10 pictures a second


def camera():
    view = mujoco.MjvCamera()
    view.lookat[:], view.distance, view.azimuth, view.elevation = (0, .5, .12), 1.15, 90, -28
    return view


def film(cube, actions, path):
    cell, view, frames = Cell(*SIZE), camera(), []
    font = ImageFont.load_default(15)
    cell.reset(cube)
    for t in range(0, len(actions)+1, EVERY):
        picture = Image.fromarray(np.hstack([cell.image(view), np.full((SIZE[0], 4, 3), 255, np.uint8), cell.image()]))
        draw = ImageDraw.Draw(picture)
        draw.text((10, 8), f"{t/FPS:.1f} s", "white", font)
        draw.text((SIZE[1]+14, 8), "camera of the policy", "white", font)
        frames.append(picture)
        for a in actions[t:t+EVERY]:
            cell.step(a)
    cell.close()
    palette = frames[len(frames)//2].quantize(96)
    frames = [f.quantize(palette=palette, dither=Image.Dither.NONE) for f in frames]
    Path(path).parent.mkdir(exist_ok=True, parents=True)
    times = [1000*EVERY//FPS]*(len(frames)-1)+[1200]
    frames[0].save(path, save_all=True, append_images=frames[1:], duration=times, loop=0)


if __name__ == "__main__":
    if sys.argv[1:2] == ["script"]:
        cube = [float(v) for v in sys.argv[2:4]]
        film(cube, script(Cell().model, cube)[0], sys.argv[4])
    elif len(sys.argv) == 5 and sys.argv[1].endswith(".pt"):
        model, cube = load(sys.argv[1]), [float(v) for v in sys.argv[2:4]]
        with crew(1) as pool:
            record = rollout(model, [cube], model.config.chunk, pool)
        print("handed over" if record["stages"].max() == 4 else "not handed over")
        film(cube, record["actions"][0], sys.argv[4])
    elif len(sys.argv) == 4:
        with np.load(sys.argv[1]) as f:
            film(f["cubes"][int(sys.argv[2])], f["actions"][int(sys.argv[2])], sys.argv[3])
    else:
        raise SystemExit(__doc__)
