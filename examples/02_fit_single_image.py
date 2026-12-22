"""Milestone 2: fit one image with Gaussians. Your first training loop.

We start from random blobs and a target picture, then repeat four steps:

    1. render   draw the current blobs with our renderer (milestone 1)
    2. compare  measure how different the render is from the target (L1 loss)
    3. backprop PyTorch computes, for every blob parameter, which way reduces the loss
    4. update   the Adam optimiser nudges every parameter a little in that direction

The blobs live in 3D but sit on the plane z = 0, facing a camera head-on, so this is
effectively 2D. That keeps the problem easy to watch. Milestone 3 does the same thing in real 3D
with many cameras.

Run:
    python examples/02_fit_single_image.py                         # built-in test picture
    python examples/02_fit_single_image.py --image my_photo.jpg    # any picture of yours

Outputs (in outputs/milestone2 by default):
    progress.png   the render at several steps, side by side, with the target at the end
    progress.gif   the same as an animation
    final.png      the last render
"""

import argparse
import math
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw

from splat.camera import Camera
from splat.gaussians import Gaussians
from splat.render import render
from splat.sh import rgb_to_sh


def test_picture(w: int, h: int) -> Image.Image:
    """A simple picture with sharp edges, smooth areas and thin lines."""
    img = Image.new("RGB", (w, h), (30, 40, 70))
    d = ImageDraw.Draw(img)
    for i in range(h):                                     # sky gradient
        d.line([(0, i), (w, i)], fill=(30 + i * 60 // h, 40 + i * 90 // h, 90 + i * 100 // h))
    d.ellipse([w * 0.62, h * 0.12, w * 0.85, h * 0.45], fill=(255, 210, 60))       # sun
    d.polygon([(0, h), (w * 0.35, h * 0.35), (w * 0.7, h)], fill=(60, 120, 70))      # hill
    d.polygon([(w * 0.4, h), (w * 0.75, h * 0.5), (w, h * 0.8), (w, h)], fill=(40, 90, 55))
    d.rectangle([w * 0.12, h * 0.72, w * 0.3, h * 0.95], fill=(200, 60, 50))        # house
    for k in range(5):                                     # thin lines are hard for blobs
        d.line([(w * 0.05, h * (0.08 + 0.04 * k)), (w * 0.5, h * (0.08 + 0.04 * k))],
               fill=(240, 240, 240), width=1)
    return img


def make_random_gaussians(n: int, half_w: float, half_h: float, pixel: float) -> Gaussians:
    """n random blobs spread over the visible part of the z = 0 plane."""
    means = torch.zeros(n, 3)
    means[:, 0] = (torch.rand(n) * 2 - 1) * half_w
    means[:, 1] = (torch.rand(n) * 2 - 1) * half_h
    # Start each blob about 2 pixels wide in x and y, and very thin in z (it is a flat disc).
    log_scales = torch.log(torch.tensor([2 * pixel, 2 * pixel, 1e-4])).repeat(n, 1)
    # A random rotation about the z axis (the viewing direction).
    angle = torch.rand(n) * math.pi
    quats = torch.stack([torch.cos(angle / 2), torch.zeros(n), torch.zeros(n), torch.sin(angle / 2)], -1)
    params = {
        "means": means,
        "log_scales": log_scales,
        "quats": quats,
        "opacity_logits": torch.zeros(n),                    # sigmoid(0) = 0.5
        "sh0": rgb_to_sh(torch.rand(n, 3))[:, None, :],      # random colours
        "shN": torch.zeros(n, 0, 3),                         # degree 0: no view dependence needed
    }
    return Gaussians(params, sh_degree=0)


def to_image(t: torch.Tensor) -> Image.Image:
    return Image.fromarray((t.detach().clamp(0, 1).cpu().numpy() * 255).astype(np.uint8))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--image", default=None, help="target picture (default: a built-in test picture)")
    ap.add_argument("--size", type=int, default=128, help="longest side of the target, in pixels")
    ap.add_argument("--gaussians", type=int, default=1500)
    ap.add_argument("--steps", type=int, default=600)
    ap.add_argument("--out", default="outputs/milestone2")
    args = ap.parse_args()

    torch.manual_seed(0)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    # ---- the target picture ---------------------------------------------------------------
    if args.image:
        target_img = Image.open(args.image).convert("RGB")
        target_img.thumbnail((args.size, args.size))
    else:
        target_img = test_picture(args.size, args.size * 3 // 4)
    W, H = target_img.size
    target = torch.from_numpy(np.asarray(target_img, dtype=np.float32) / 255.0).to(device)

    # ---- a camera 1 unit in front of the z = 0 plane, looking straight at it -----------------
    cam = Camera.look_at([0, 0, -1], [0, 0, 0], width=W, height=H, fov_deg=60).to(device)
    half_w, half_h = cam.cx / cam.fx, cam.cy / cam.fy     # visible half-size of the plane at z = 0
    pixel = 1.0 / cam.fx                                  # size of one pixel on the plane

    gaussians = make_random_gaussians(args.gaussians, half_w, half_h, pixel).to(device)
    background = torch.zeros(3, device=device)

    # ---- one learning rate per kind of parameter ----------------------------------------------
    # Positions move in plane units (the image is about 1.15 units wide); scales are in log space;
    # colours and opacity in their raw (pre-activation) units.
    p = gaussians.params
    optimizer = torch.optim.Adam([
        {"params": [p["means"]], "lr": 2e-3},
        {"params": [p["log_scales"]], "lr": 2e-2},
        {"params": [p["quats"]], "lr": 2e-2},
        {"params": [p["opacity_logits"]], "lr": 5e-2},
        {"params": [p["sh0"]], "lr": 2e-2},
    ])

    snapshot_steps = sorted({0, 10, 25, 50, 100, 200, 400, args.steps})
    snapshots = []
    t0 = time.time()
    for step in range(args.steps + 1):
        rendered = render(gaussians, cam, background=background).image   # 1. render
        loss = (rendered - target).abs().mean()                          # 2. compare (L1)

        if step in snapshot_steps:
            mse = ((rendered.detach().clamp(0, 1) - target) ** 2).mean()
            psnr = -10 * torch.log10(mse)
            print(f"step {step:5d}  loss {loss.item():.4f}  PSNR {psnr.item():5.2f} dB  "
                  f"({time.time() - t0:.1f}s)")
            snapshots.append((step, to_image(rendered)))
        if step == args.steps:
            break

        optimizer.zero_grad()
        loss.backward()                                                  # 3. backprop
        optimizer.step()                                                 # 4. update

    # ---- save the progress -----------------------------------------------------------------
    final = snapshots[-1][1]
    final.save(out / "final.png")
    frames = [img for _, img in snapshots] + [target_img]
    strip = Image.new("RGB", (W * len(frames) + 4 * (len(frames) - 1), H + 14), (255, 255, 255))
    d = ImageDraw.Draw(strip)
    for i, img in enumerate(frames):
        x = i * (W + 4)
        strip.paste(img, (x, 14))
        d.text((x + 2, 1), "target" if i == len(frames) - 1 else f"step {snapshots[i][0]}", fill=(0, 0, 0))
    strip.save(out / "progress.png")
    frames[0].save(out / "progress.gif", save_all=True, append_images=frames[1:-1],
                   duration=400, loop=0)
    print(f"Saved {out / 'progress.png'}, {out / 'progress.gif'} and {out / 'final.png'}")


if __name__ == "__main__":
    main()
