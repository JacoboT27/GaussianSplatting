"""Milestone 3: recover a 3D scene from photos taken by known cameras.

Same loop as milestone 2 (render, compare, backprop, update), now in real 3D:

  * The "photos" are renders of the milestone 1 snowman scene from cameras on a circle around
    it. Because we made them ourselves, the camera poses are known exactly: no COLMAP yet.
  * We start from random blobs scattered in a box around the scene.
  * Every step picks ONE training camera at random and fits the render to that photo. No single
    photo pins down depth; only fitting all of them at once does.
  * Some cameras are held out: never used for training, only to check the result from new
    viewpoints. A good score there means we learnt the 3D scene, not just the photos.

Run:
    python examples/03_fit_synthetic_scene.py
    python examples/03_fit_synthetic_scene.py --views 1     # experiment: a single training photo

Outputs (in outputs/milestone3 by default):
    progress.png    held-out view at several steps, then the true held-out photo
    heldout.png     every held-out view: true photo (top) vs our render (bottom)
    orbit.gif       the trained scene from a full circle of cameras
    scene.ply       the trained Gaussians (open in https://superspl.at/editor)
"""

import argparse
import importlib
import math
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw

from splat.camera import Camera
from splat.gaussians import Gaussians
from splat.io.ply import save_ply
from splat.render import render
from splat.sh import rgb_to_sh

sys.path.insert(0, str(Path(__file__).parent))
make_scene = importlib.import_module("01_render_handmade_scene").make_scene   # the snowman


def orbit_cameras(n: int, size: int, offset: float = 0.0, height: float = -1.2) -> list[Camera]:
    """n cameras evenly spaced on a circle around the scene, looking at its centre."""
    cams = []
    for i in range(n):
        a = 2 * math.pi * (i + offset) / n
        eye = [3.2 * math.sin(a), height, -3.2 * math.cos(a)]
        cams.append(Camera.look_at(eye, [0, 0, 0], width=size, height=size, fov_deg=55))
    return cams


def random_gaussians(n: int) -> Gaussians:
    """n random blobs in a box that contains the scene, with SH degree 1 (view-dependent colour)."""
    lo, hi = torch.tensor([-1.6, -0.9, -1.6]), torch.tensor([1.6, 0.7, 1.6])
    params = {
        "means": lo + torch.rand(n, 3) * (hi - lo),
        "log_scales": torch.full((n, 3), math.log(0.05)),
        "quats": torch.tensor([1.0, 0, 0, 0]).repeat(n, 1),
        "opacity_logits": torch.full((n,), math.log(0.1 / 0.9)),   # opacity 0.1
        "sh0": rgb_to_sh(torch.rand(n, 3))[:, None, :],
        "shN": torch.zeros(n, 3, 3),
    }
    return Gaussians(params, sh_degree=1)


def psnr(a: torch.Tensor, b: torch.Tensor) -> float:
    return float(-10 * torch.log10(((a.clamp(0, 1) - b) ** 2).mean()))


def to_image(t: torch.Tensor) -> Image.Image:
    return Image.fromarray((t.detach().clamp(0, 1).cpu().numpy() * 255).astype(np.uint8))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--views", type=int, default=24, help="number of training cameras")
    ap.add_argument("--gaussians", type=int, default=4000)
    ap.add_argument("--steps", type=int, default=1500)
    ap.add_argument("--size", type=int, default=96, help="image size in pixels")
    ap.add_argument("--out", default="outputs/milestone3")
    args = ap.parse_args()

    torch.manual_seed(0)
    random.seed(0)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    bg = torch.tensor([0.08, 0.09, 0.12], device=device)

    # ---- 1. make the "photos": render the true scene from known cameras ---------------------
    true_scene = make_scene().to(device)
    train_cams = [c.to(device) for c in orbit_cameras(args.views, args.size)]
    # held-out cameras sit between training cameras and slightly higher, never seen in training
    test_cams = [c.to(device) for c in orbit_cameras(4, args.size, offset=0.37, height=-1.5)]
    with torch.no_grad():
        train_imgs = [render(true_scene, c, background=bg).image for c in train_cams]
        test_imgs = [render(true_scene, c, background=bg).image for c in test_cams]

    # ---- 2. start from random blobs and optimise ---------------------------------------------
    model = random_gaussians(args.gaussians).to(device)
    p = model.params
    optimizer = torch.optim.Adam([
        {"params": [p["means"]], "lr": 3e-3},
        {"params": [p["log_scales"]], "lr": 1e-2},
        {"params": [p["quats"]], "lr": 1e-2},
        {"params": [p["opacity_logits"]], "lr": 5e-2},
        {"params": [p["sh0"]], "lr": 1e-2},
        {"params": [p["shN"]], "lr": 1e-2 / 20},
    ])

    def eval_heldout():
        with torch.no_grad():
            renders = [render(model, c, background=bg).image for c in test_cams]
        return renders, float(np.mean([psnr(r, t) for r, t in zip(renders, test_imgs)]))

    snapshot_steps = sorted({0, 50, 200, 500, 1000, args.steps})
    snapshots = []
    t0 = time.time()
    for step in range(args.steps + 1):
        if step in snapshot_steps:
            renders, test_psnr = eval_heldout()
            snapshots.append((step, to_image(renders[0])))
            print(f"step {step:5d}  held-out PSNR {test_psnr:5.2f} dB  ({time.time() - t0:.0f}s)")
        if step == args.steps:
            break

        i = random.randrange(len(train_cams))                         # one random training view
        rendered = render(model, train_cams[i], background=bg).image  # 1. render
        loss = (rendered - train_imgs[i]).abs().mean()                # 2. compare
        optimizer.zero_grad()
        loss.backward()                                               # 3. backprop
        optimizer.step()                                              # 4. update

    with torch.no_grad():
        train_psnr = np.mean([psnr(render(model, c, background=bg).image, t)
                              for c, t in zip(train_cams, train_imgs)])
    print(f"final: training views {train_psnr:.2f} dB, held-out views {test_psnr:.2f} dB")

    # ---- 3. save results ---------------------------------------------------------------------
    S = args.size
    frames = [img for _, img in snapshots] + [to_image(test_imgs[0])]
    strip = Image.new("RGB", (len(frames) * (S + 4), S + 14), (255, 255, 255))
    d = ImageDraw.Draw(strip)
    for k, img in enumerate(frames):
        strip.paste(img, (k * (S + 4), 14))
        d.text((k * (S + 4) + 2, 1), "true" if k == len(frames) - 1 else f"step {snapshots[k][0]}", fill=(0, 0, 0))
    strip.save(out / "progress.png")

    grid = Image.new("RGB", (len(test_cams) * S, 2 * S))
    for k, (r, t) in enumerate(zip(renders, test_imgs)):
        grid.paste(to_image(t), (k * S, 0))
        grid.paste(to_image(r), (k * S, S))
    grid.save(out / "heldout.png")

    with torch.no_grad():
        orbit = [to_image(render(model, c.to(device), background=bg).image)
                 for c in orbit_cameras(36, S, offset=0.5)]
    orbit[0].save(out / "orbit.gif", save_all=True, append_images=orbit[1:], duration=60, loop=0)
    save_ply(model, out / "scene.ply")
    print(f"Saved progress.png, heldout.png, orbit.gif and scene.ply in {out}")


if __name__ == "__main__":
    main()
