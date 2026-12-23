"""Milestone 4: train on a real scene.

The loop is exactly milestone 3's (render one camera, compare, backprop, update). Only the
inputs change:

  * cameras  come from COLMAP (`sparse/0`) instead of being placed by hand
  * photos   are real photos instead of renders of a known scene
  * start    one Gaussian per COLMAP sparse point, with that point's colour, instead of random
             blobs in a box. Each starts as a small sphere sized by the distance to its
             3 nearest neighbours, so neighbouring blobs just touch.

Three standard 3DGS training details are added, each a few lines:
  * loss = 0.8 * L1 + 0.2 * (1 - SSIM). SSIM compares local structure (edges, texture), not just
    colour, which keeps fine detail sharp.
  * SH warm-up: train only the base colour first, then unlock one more SH degree every 1000
    steps, up to 3. View-dependent effects are learnt after the geometry has settled.
  * the position learning rate decays from 1.6e-4 to 1.6e-6 (times the scene size) over the run.

Not here yet: densification (adding and removing Gaussians). The number of Gaussians stays what
COLMAP gave us, so thin structures and texture-less areas (few sparse points) stay blurry.
That is milestone 5.

Run:
    python scripts/download_data.py --scene bonsai --resolution images_8
    python examples/04_train_real_scene.py data/bonsai --images images_8

Outputs (in outputs/milestone4_<scene> by default):
    test_views.png   held-out photos (top) vs our renders (bottom)
    flythrough.gif   renders along the camera path of the capture
    scene.ply        the trained scene, open it at https://superspl.at/editor
    log.txt          loss and held-out PSNR / SSIM during training
"""

import argparse
import math
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from splat.gaussians import Gaussians
from splat.io.colmap import find_sparse_dir, read_model
from splat.io.ply import save_ply
from splat.render import render


# ---------------------------------------------------------------------------------------------
# SSIM (structural similarity), written out: compares local means, variances and covariance
# of the two images in an 11x11 Gaussian window. 1 = identical.
# ---------------------------------------------------------------------------------------------
def ssim(a: torch.Tensor, b: torch.Tensor, window: int = 11, sigma: float = 1.5) -> torch.Tensor:
    """a, b: (H, W, 3) in [0, 1]."""
    a, b = a.permute(2, 0, 1)[None], b.permute(2, 0, 1)[None]          # -> (1, 3, H, W)
    x = torch.arange(window, device=a.device, dtype=a.dtype) - window // 2
    g = torch.exp(-x**2 / (2 * sigma**2))
    g = (g / g.sum())
    kernel = (g[:, None] * g[None, :]).expand(3, 1, window, window)
    blur = lambda t: F.conv2d(t, kernel, padding=window // 2, groups=3)
    mu_a, mu_b = blur(a), blur(b)
    var_a = blur(a * a) - mu_a**2
    var_b = blur(b * b) - mu_b**2
    cov = blur(a * b) - mu_a * mu_b
    C1, C2 = 0.01**2, 0.03**2
    s = ((2 * mu_a * mu_b + C1) * (2 * cov + C2)) / ((mu_a**2 + mu_b**2 + C1) * (var_a + var_b + C2))
    return s.mean()


def psnr(a, b):
    return float(-10 * torch.log10(((a.clamp(0, 1) - b) ** 2).mean()))


def to_image(t):
    return Image.fromarray((t.detach().clamp(0, 1).cpu().numpy() * 255).astype(np.uint8))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("scene", help="scene folder with sparse/0 and an images folder")
    ap.add_argument("--images", default="images_8", help="image subfolder (images_8 = 1/8 resolution)")
    ap.add_argument("--steps", type=int, default=7000)
    ap.add_argument("--max-gaussians", type=int, default=150_000,
                    help="keep at most this many sparse points (random subset) to bound memory")
    ap.add_argument("--test-every", type=int, default=8, help="hold out every Nth photo (standard: 8)")
    ap.add_argument("--eval-every", type=int, default=1000)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    torch.manual_seed(0)
    random.seed(0)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    scene = Path(args.scene)
    out = Path(args.out or f"outputs/milestone4_{scene.name}")
    out.mkdir(parents=True, exist_ok=True)
    log = open(out / "log.txt", "w")

    def say(msg):
        print(msg)
        log.write(msg + "\n")
        log.flush()

    # ---- 1. cameras and photos from COLMAP --------------------------------------------------
    model = read_model(find_sparse_dir(scene))
    img_dir = scene / args.images
    cams = model.to_cameras()
    first = Image.open(img_dir / cams[0].name)
    factor = first.width / cams[0].width       # COLMAP intrinsics are for the full-size photos
    cams = [c.scaled(factor) for c in cams]
    photos = [torch.from_numpy(np.asarray(Image.open(img_dir / c.name).convert("RGB"),
                                          dtype=np.float32) / 255.0) for c in cams]
    for c, p in zip(cams, photos):              # rounding can make the scaled size 1 px off
        c.height, c.width = p.shape[0], p.shape[1]

    test_ids = list(range(0, len(cams), args.test_every))
    train_ids = [i for i in range(len(cams)) if i not in test_ids]
    cams = [c.to(device) for c in cams]
    photos = [p.to(device) for p in photos]
    W, H = cams[0].width, cams[0].height
    say(f"{len(train_ids)} training and {len(test_ids)} held-out photos of {W}x{H} on {device}")

    # Scene size: how far the cameras are from their centre. Sets the position learning rate.
    centres = torch.stack([c.center for c in cams])
    extent = 1.1 * (centres - centres.mean(0)).norm(dim=1).max().item()

    # ---- 2. one Gaussian per sparse point ------------------------------------------------------
    xyz = torch.from_numpy(model.xyz)
    rgb = torch.from_numpy(model.rgb).float() / 255.0
    if len(xyz) > args.max_gaussians:
        keep = torch.randperm(len(xyz))[: args.max_gaussians]
        xyz, rgb = xyz[keep], rgb[keep]
    gaussians = Gaussians.from_points(xyz.to(device), rgb.to(device), sh_degree=3).to(device)
    say(f"{len(gaussians)} Gaussians from COLMAP's {len(model.xyz)} sparse points, scene extent {extent:.2f}")

    p = gaussians.params
    lr_means = 1.6e-4 * extent
    optimizer = torch.optim.Adam([
        {"params": [p["means"]], "lr": lr_means, "name": "means"},
        {"params": [p["log_scales"]], "lr": 5e-3},
        {"params": [p["quats"]], "lr": 1e-3},
        {"params": [p["opacity_logits"]], "lr": 5e-2},
        {"params": [p["sh0"]], "lr": 2.5e-3},
        {"params": [p["shN"]], "lr": 2.5e-3 / 20},
    ], eps=1e-15)
    background = torch.zeros(3, device=device)

    def evaluate():
        with torch.no_grad():
            renders = [render(gaussians, cams[i], sh_degree=sh_degree, background=background).image
                       for i in test_ids]
            ps = np.mean([psnr(r, photos[i]) for r, i in zip(renders, test_ids)])
            ss = np.mean([ssim(r.clamp(0, 1), photos[i]).item() for r, i in zip(renders, test_ids)])
        return renders, ps, ss

    # ---- 3. train -------------------------------------------------------------------------------
    t0 = time.time()
    order = []
    for step in range(1, args.steps + 1):
        sh_degree = min(3, (step - 1) // 1000)                       # SH warm-up
        frac = step / args.steps                                     # exponential lr decay
        optimizer.param_groups[0]["lr"] = lr_means * (0.01 ** frac)

        if not order:                                                # every photo once per epoch
            order = random.sample(train_ids, len(train_ids))
        i = order.pop()

        rendered = render(gaussians, cams[i], sh_degree=sh_degree, background=background).image
        l1 = (rendered - photos[i]).abs().mean()
        loss = 0.8 * l1 + 0.2 * (1 - ssim(rendered, photos[i]))
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()

        if step % 100 == 0:
            mem = f", {torch.cuda.max_memory_allocated() / 2**30:.1f} GB peak" if device == "cuda" else ""
            say(f"step {step:6d}  loss {loss.item():.4f}  {(time.time() - t0) / step:.2f} s/step{mem}")
        if step % args.eval_every == 0 or step == args.steps:
            _, ps, ss = evaluate()
            say(f"  held-out: PSNR {ps:.2f} dB  SSIM {ss:.3f}")

    # ---- 4. save --------------------------------------------------------------------------------
    renders, ps, ss = evaluate()
    say(f"final held-out: PSNR {ps:.2f} dB  SSIM {ss:.3f}  ({(time.time() - t0) / 60:.1f} min)")

    show = list(range(min(4, len(test_ids))))
    sheet = Image.new("RGB", (W * len(show), H * 2))
    for k, j in enumerate(show):
        sheet.paste(to_image(photos[test_ids[j]]), (k * W, 0))
        sheet.paste(to_image(renders[j]), (k * W, H))
    sheet.save(out / "test_views.png")

    with torch.no_grad():
        frames = [to_image(render(gaussians, cams[i], background=background).image)
                  for i in range(0, len(cams), max(1, len(cams) // 60))]
    frames[0].save(out / "flythrough.gif", save_all=True, append_images=frames[1:], duration=80, loop=0)
    save_ply(gaussians, out / "scene.ply")
    say(f"Saved test_views.png, flythrough.gif and scene.ply in {out}")


if __name__ == "__main__":
    main()
