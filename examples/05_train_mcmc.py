"""Milestone 5: the step 7 training loop plus MCMC densification.

Everything is as in 04_train_real_scene.py except the lines marked  # MCMC  :
  * start from the same 150k COLMAP points and opacity 0.1 as step 7. MCMC then keeps the
    count at the cap and only *moves* Gaussians: dead ones are relocated to where live ones are.
    A GPU comparison at 1,000 steps (scripts/mcmc_ablation.py) found this best of the settings
    tried, about level with step 7: 25.30 dB vs 25.20. The paper's choices did worse in our short
    runs: starting at opacity 0.5 cost about 1.5 dB (our guess: blobs as large as ours, at 0.5,
    cover each other and take long to thin out), and starting from fewer points and growing cost about
    0.6 dB, since until it reaches the cap it simply has fewer Gaussians. Both are still flags:
    --init-opacity 0.5, --init-points 100000. (The paper also starts Gaussians 10x smaller,
    --init-scale 0.1, which left holes in our short CPU runs.)
  * add the opacity and scale regularisers to the loss;
  * after each optimizer step, call densifier.step(): every 100 steps it relocates dead
    Gaussians and adds 5% more up to the cap (none with the default start, already at the cap), and every step it adds a little noise to nearly transparent ones.

The densification itself is in splat/train/densify_mcmc.py.

Run (same steps as your step 7 baseline, to compare):
    python examples/05_train_mcmc.py data/bonsai --images images_8 --steps 2000

Outputs (in outputs/milestone5_<scene>): test_views.png, flythrough.gif, scene.ply, log.txt,
as in step 7. The log also shows the Gaussian count and how many were relocated or added.
"""

import argparse
import importlib
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from splat.gaussians import Gaussians, knn_mean_distance
from splat.io.colmap import find_sparse_dir, read_model
from splat.io.ply import save_ply
from splat.render import render
from splat.train.densify_mcmc import MCMCDensifier

sys.path.insert(0, str(Path(__file__).parent))
step7 = importlib.import_module("04_train_real_scene")         # reuse ssim, psnr, to_image
ssim, psnr, to_image = step7.ssim, step7.psnr, step7.to_image


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("scene")
    ap.add_argument("--images", default="images_8")
    ap.add_argument("--steps", type=int, default=7000)
    ap.add_argument("--init-points", type=int, default=150_000, help="Gaussians to start from")   # MCMC
    ap.add_argument("--cap", type=int, default=150_000, help="maximum number of Gaussians")      # MCMC
    ap.add_argument("--refine-start", type=int, default=500)                                     # MCMC
    ap.add_argument("--init-scale", type=float, default=1.0,
                    help="starting size as a multiple of the neighbour distance (the paper uses 0.1 "
                         "for 30k-step runs; in short runs that leaves gaps that take long to close)")
    ap.add_argument("--init-opacity", type=float, default=0.1)                                    # MCMC
    ap.add_argument("--no-noise", action="store_true", help="experiment: switch off position noise")
    ap.add_argument("--no-reg", action="store_true", help="experiment: switch off the regularisers")
    ap.add_argument("--stop-at", type=int, default=None,
                    help="stop early at this step, keeping the --steps schedule (for quick comparisons)")
    ap.add_argument("--test-every", type=int, default=8)
    ap.add_argument("--eval-every", type=int, default=1000)
    ap.add_argument("--out", default=None)
    ap.add_argument("--backend", choices=["torch", "gsplat"], default="torch",
                    help="renderer: ours in plain PyTorch, or gsplat's CUDA kernels (milestone 6b)")
    args = ap.parse_args()

    torch.manual_seed(0)
    random.seed(0)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    scene = Path(args.scene)
    out = Path(args.out or f"outputs/milestone5_{scene.name}")
    out.mkdir(parents=True, exist_ok=True)
    log = open(out / "log.txt", "w")

    def say(msg):
        print(msg)
        log.write(msg + "\n")
        log.flush()

    # ---- cameras and photos: exactly as step 7 ----------------------------------------------------
    model = read_model(find_sparse_dir(scene))
    img_dir = scene / args.images
    cams = model.to_cameras()
    factor = Image.open(img_dir / cams[0].name).width / cams[0].width
    cams = [c.scaled(factor) for c in cams]
    photos = [torch.from_numpy(np.asarray(Image.open(img_dir / c.name).convert("RGB"),
                                          dtype=np.float32) / 255.0) for c in cams]
    for c, p in zip(cams, photos):
        c.height, c.width = p.shape[0], p.shape[1]
    test_ids = list(range(0, len(cams), args.test_every))
    train_ids = [i for i in range(len(cams)) if i not in test_ids]
    cams = [c.to(device) for c in cams]
    photos = [p.to(device) for p in photos]
    W, H = cams[0].width, cams[0].height
    centres = torch.stack([c.center for c in cams])
    extent = 1.1 * (centres - centres.mean(0)).norm(dim=1).max().item()
    say(f"{len(train_ids)} training and {len(test_ids)} held-out photos of {W}x{H} on {device}, "
        f"{args.backend} renderer")

    # ---- start: as step 7, but the size and opacity are flags ---------------------------- # MCMC
    xyz = torch.from_numpy(model.xyz)
    rgb = torch.from_numpy(model.rgb).float() / 255.0
    if len(xyz) > args.init_points:
        keep = torch.randperm(len(xyz))[: args.init_points]
        xyz, rgb = xyz[keep], rgb[keep]
    xyz, rgb = xyz.to(device), rgb.to(device)
    gaussians = Gaussians.from_points(xyz, rgb, sh_degree=3, init_opacity=args.init_opacity,
                                      init_scale=args.init_scale * knn_mean_distance(xyz, k=3)).to(device)
    densifier = MCMCDensifier(cap_max=args.cap, refine_start=args.refine_start,
                              refine_stop=int(0.8 * args.steps),
                              noise_lr=0.0 if args.no_noise else 5e5)
    say(f"start with {len(gaussians)} Gaussians, cap {args.cap}")

    p = gaussians.params
    lr_means = 1.6e-4 * extent
    optimizer = torch.optim.Adam([
        {"params": [p["means"]], "lr": lr_means},
        {"params": [p["log_scales"]], "lr": 5e-3},
        {"params": [p["quats"]], "lr": 1e-3},
        {"params": [p["opacity_logits"]], "lr": 5e-2},
        {"params": [p["sh0"]], "lr": 2.5e-3},
        {"params": [p["shN"]], "lr": 2.5e-3 / 20},
    ], eps=1e-15)
    background = torch.zeros(3, device=device)

    def evaluate():
        with torch.no_grad():
            renders = [render(gaussians, cams[i], sh_degree=sh_degree, background=background,
                              backend=args.backend).image
                       for i in test_ids]
            ps = np.mean([psnr(r, photos[i]) for r, i in zip(renders, test_ids)])
            ss = np.mean([ssim(r.clamp(0, 1), photos[i]).item() for r, i in zip(renders, test_ids)])
        return renders, ps, ss

    # ---- train ---------------------------------------------------------------------------------------
    t0 = time.time()
    order, moved = [], {"relocated": 0, "added": 0}
    last = args.stop_at or args.steps
    for step in range(1, last + 1):
        sh_degree = min(3, (step - 1) // 1000)
        lr_now = lr_means * (0.01 ** (step / args.steps))
        optimizer.param_groups[0]["lr"] = lr_now
        if not order:
            order = random.sample(train_ids, len(train_ids))
        i = order.pop()

        rendered = render(gaussians, cams[i], sh_degree=sh_degree, background=background,
                          backend=args.backend).image
        loss = 0.8 * (rendered - photos[i]).abs().mean() + 0.2 * (1 - ssim(rendered, photos[i]))
        if not args.no_reg:
            loss = loss + densifier.regularization(gaussians)                          # MCMC
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        for k, v in densifier.step(step, gaussians, optimizer, lr_now).items():         # MCMC
            moved[k] += v

        if step % 100 == 0:
            mem = f", {torch.cuda.max_memory_allocated() / 2**30:.1f} GB peak" if device == "cuda" else ""
            say(f"step {step:6d}  loss {loss.item():.4f}  {(time.time() - t0) / step:.2f} s/step{mem}  "
                f"{len(gaussians)} Gaussians (last 100 steps: {moved['relocated']} relocated, {moved['added']} added)")
            moved = {"relocated": 0, "added": 0}
        if step % args.eval_every == 0 or step == last:
            _, ps, ss = evaluate()
            say(f"  held-out: PSNR {ps:.2f} dB  SSIM {ss:.3f}")

    # ---- save: exactly as step 7 ------------------------------------------------------------------
    renders, ps, ss = evaluate()
    say(f"final held-out: PSNR {ps:.2f} dB  SSIM {ss:.3f}  with {len(gaussians)} Gaussians  "
        f"({(time.time() - t0) / 60:.1f} min)")
    show = list(range(min(4, len(test_ids))))
    sheet = Image.new("RGB", (W * len(show), H * 2))
    for k, j in enumerate(show):
        sheet.paste(to_image(photos[test_ids[j]]), (k * W, 0))
        sheet.paste(to_image(renders[j]), (k * W, H))
    sheet.save(out / "test_views.png")
    with torch.no_grad():
        frames = [to_image(render(gaussians, cams[i], background=background, backend=args.backend).image)
                  for i in range(0, len(cams), max(1, len(cams) // 60))]
    frames[0].save(out / "flythrough.gif", save_all=True, append_images=frames[1:], duration=80, loop=0)
    save_ply(gaussians, out / "scene.ply")
    say(f"Saved test_views.png, flythrough.gif and scene.ply in {out}")


if __name__ == "__main__":
    main()
