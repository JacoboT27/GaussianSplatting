"""Milestone 1: build a tiny scene by hand and render it from an orbiting camera.

No training, no data: just Gaussians, projection and the rasterizer. Things to try:
  * change a scale to make a blob flat or needle-like
  * rotate a blob with its quaternion
  * lower an opacity and watch what is behind it show through
  * give the ring blobs larger degree-1 SH values and watch their colour change as you orbit

Run:
    python examples/01_render_handmade_scene.py --out outputs/milestone1
"""

import argparse
import math
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from splat.camera import Camera
from splat.gaussians import Gaussians
from splat.io.ply import save_ply
from splat.render import render
from splat.sh import rgb_to_sh


def quat_about_axis(axis, angle):
    axis = torch.as_tensor(axis, dtype=torch.float32)
    axis = axis / axis.norm()
    return torch.cat([torch.tensor([math.cos(angle / 2)]), axis * math.sin(angle / 2)])


def make_scene() -> Gaussians:
    means, scales, quats, opac, rgb, sh1 = [], [], [], [], [], []

    def add(mean, scale, color, opacity=0.95, quat=(1.0, 0, 0, 0), view_dep=(0, 0, 0)):
        means.append(mean); scales.append(scale); quats.append(torch.as_tensor(quat, dtype=torch.float32))
        opac.append(opacity); rgb.append(color); sh1.append(view_dep)

    # A flat floor: many thin discs on a grid (y is down in our world, so the floor is at +y).
    for x in np.linspace(-1.6, 1.6, 41):
        for z in np.linspace(-1.6, 1.6, 41):
            if x * x + z * z < 2.6:
                checker = (math.floor(x * 2.5) + math.floor(z * 2.5)) % 2
                add([x, 0.6, z], [0.05, 0.006, 0.05], [0.55, 0.6, 0.5] if checker else [0.3, 0.35, 0.3])

    # A snowman: three spheres, each made of many small Gaussians scattered over its surface.
    # Real trained scenes look like this up close: surfaces are covered by lots of small blobs.
    rng = np.random.default_rng(0)
    for centre_y, radius in [(0.3, 0.3), (-0.15, 0.22), (-0.5, 0.15)]:
        n_pts = int(2500 * radius**2) + 60
        dirs = rng.normal(size=(n_pts, 3))
        dirs /= np.linalg.norm(dirs, axis=1, keepdims=True)
        for d in dirs:
            shade = 0.85 + 0.1 * d[1]          # a little darker on top, fake lighting
            add(list(np.array([0, centre_y, 0]) + radius * d), [0.035] * 3, [shade, shade, shade + 0.03])
    # Two coal eyes
    add([-0.05, -0.55, -0.14], [0.018] * 3, [0.05, 0.05, 0.05])
    add([0.05, -0.55, -0.14], [0.018] * 3, [0.05, 0.05, 0.05])
    # A long, rotated "arm": an anisotropic Gaussian
    add([0.38, -0.2, 0], [0.18, 0.012, 0.012], [0.45, 0.3, 0.15], quat=quat_about_axis([0, 0, 1], -0.5))
    # A carrot nose: thin and pointing at -z
    add([0, -0.5, -0.2], [0.015, 0.015, 0.06], [1.0, 0.5, 0.1])
    # A semi-transparent red ring around it, whose colour changes with viewing direction (SH degree 1)
    for i in range(24):
        a = 2 * math.pi * i / 24
        add([1.1 * math.cos(a), 0.0, 1.1 * math.sin(a)], [0.05, 0.05, 0.05], [0.8, 0.15, 0.15],
            opacity=0.7, view_dep=[1.2, 0.0, 0.0])

    n = len(means)
    sh0 = rgb_to_sh(torch.tensor(rgb, dtype=torch.float32))[:, None, :]
    shN = torch.zeros(n, 3, 3)
    # degree-1 coefficient for the x direction (index 3) tints the blue channel
    shN[:, 2, 2] = torch.tensor([v[0] for v in sh1], dtype=torch.float32)
    params = {
        "means": torch.tensor(means, dtype=torch.float32),
        "log_scales": torch.log(torch.tensor(scales, dtype=torch.float32)),
        "quats": torch.stack(quats),
        "opacity_logits": torch.logit(torch.tensor(opac, dtype=torch.float32)),
        "sh0": sh0,
        "shN": shN,
    }
    return Gaussians(params, sh_degree=1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="outputs/milestone1")
    ap.add_argument("--frames", type=int, default=36)
    ap.add_argument("--size", type=int, default=256)
    args = ap.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    scene = make_scene().to(device)
    bg = torch.tensor([0.08, 0.09, 0.12], device=device)

    frames = []
    with torch.no_grad():
        for i in range(args.frames):
            a = 2 * math.pi * i / args.frames
            eye = [3.2 * math.sin(a), -1.2, -3.2 * math.cos(a)]
            cam = Camera.look_at(eye, [0, 0, 0], width=args.size, height=args.size, fov_deg=55).to(device)
            img = render(scene, cam, background=bg).image.clamp(0, 1)
            frames.append(Image.fromarray((img.cpu().numpy() * 255).astype(np.uint8)))

    frames[0].save(out / "frame_000.png")
    frames[0].save(out / "orbit.gif", save_all=True, append_images=frames[1:], duration=60, loop=0)
    save_ply(scene, out / "scene.ply")
    print(f"{len(scene)} Gaussians -> {out}/orbit.gif and {out}/scene.ply")


if __name__ == "__main__":
    main()
