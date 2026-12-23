"""Check a capture before spending an hour training on it.

What makes a good splatting capture (see docs/capture.md):
  * enough views: roughly 100-300 photos (or frames)
  * sharp: no motion blur
  * consistent: same resolution and exposure for every image
  * well connected: COLMAP should place (register) nearly every photo

This module reports all of that, and, when a COLMAP model exists, draws the sparse points onto
a few photos. If the dots sit on the matching features of the photo, the camera poses and our
projection maths are both right.

Usage:
    python -m splat.capture.check <scene folder or image folder> [--images images_4]
"""

from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw

from ..io.colmap import find_sparse_dir, read_model
from ..io.frames import list_images, sharpness


def check_capture(scene: str | Path, images_subdir: str | None = None,
                  out_dir: str | Path | None = None) -> dict:
    scene = Path(scene)
    img_dir = scene / images_subdir if images_subdir else (scene / "images" if (scene / "images").is_dir() else scene)
    images = list_images(img_dir)
    report: dict = {"image_folder": str(img_dir), "num_images": len(images), "warnings": []}
    warn = report["warnings"].append
    if not images:
        warn(f"No images found in {img_dir}")
        return report

    sizes = Counter(Image.open(p).size for p in images)
    report["resolutions"] = {f"{w}x{h}": n for (w, h), n in sizes.items()}
    if len(sizes) > 1:
        warn("Images have different resolutions; use one camera and one zoom level for the whole capture.")
    if len(images) < 50:
        warn(f"Only {len(images)} images. Aim for 100-300 for a full 360 degree scene.")

    scores = np.array([sharpness(p) for p in images])
    median = float(np.median(scores))
    blurry = [p.name for p, s in zip(images, scores) if s < 0.35 * median]
    report["sharpness_median"] = round(median, 1)
    report["blurry_images"] = blurry
    if blurry:
        warn(f"{len(blurry)} images look blurry compared to the rest (listed under blurry_images).")

    sparse = find_sparse_dir(scene)
    if sparse is None:
        report["colmap"] = "no COLMAP model yet (it is created by the pose step)"
        return report

    model = read_model(sparse)
    registered = {img.name for img in model.images.values()}
    names = {p.name for p in images}
    report["colmap"] = {
        "registered_images": len(registered & names),
        "registration_rate": round(len(registered & names) / len(names), 3),
        "sparse_points": int(model.xyz.shape[0]),
        "mean_reprojection_error_px": round(float(model.error.mean()), 3),
    }
    if report["colmap"]["registration_rate"] < 0.9:
        warn("COLMAP placed fewer than 90% of the images; add overlap between neighbouring shots.")

    jumps = path_jumps(model)
    report["colmap"]["camera_path_jumps"] = jumps
    if jumps:
        warn(f"The camera path jumps between {len(jumps)} pair(s) of consecutive images "
             f"(first: {jumps[0]}). In a video that means some cameras were misplaced: look at "
             f"camera_map.png. Matching on larger images usually fixes it.")

    if out_dir is not None:
        report["overlays"] = [str(p) for p in draw_point_overlays(model, img_dir, Path(out_dir))]
        report["camera_map"] = str(draw_camera_map(model, Path(out_dir) / "camera_map.png"))
    return report


def draw_point_overlays(model, img_dir: Path, out_dir: Path, count: int = 3) -> list[Path]:
    """Project the sparse points into a few photos with our own Camera maths and draw them."""
    out_dir.mkdir(parents=True, exist_ok=True)
    cams = model.to_cameras()
    # A few thousand points are enough to judge alignment; all of them hide the photo.
    pick = np.random.default_rng(0).permutation(len(model.xyz))[:4000]
    xyz = torch.from_numpy(model.xyz[pick])
    written = []
    for cam in cams[:: max(1, len(cams) // count)][:count]:
        img = Image.open(img_dir / cam.name).convert("RGB")
        cam = cam.scaled(img.width / cam.width)          # COLMAP intrinsics are for full resolution
        p = xyz @ cam.R.T + cam.t
        keep = p[:, 2] > 0.01
        u = cam.fx * p[keep, 0] / p[keep, 2] + cam.cx
        v = cam.fy * p[keep, 1] / p[keep, 2] + cam.cy
        draw = ImageDraw.Draw(img)
        r = max(1.0, img.width / 400)
        for x, y in zip(u.tolist(), v.tolist()):
            if 0 <= x < img.width and 0 <= y < img.height:
                draw.ellipse([x - r, y - r, x + r, y + r], fill=(255, 0, 255))
        path = out_dir / f"points_on_{Path(cam.name).stem}.jpg"
        img.save(path, quality=90)
        written.append(path)
    return written


def path_jumps(model, factor: float = 5.0) -> list[str]:
    """Consecutive images (by file name) whose cameras are much further apart than usual.

    In a video, neighbouring frames are taken a fraction of a second apart, so the camera moves
    a similar small amount each time. A step `factor` times the median step means COLMAP put a
    camera, or a whole block of them, in the wrong place.
    """
    cams = model.to_cameras()
    if len(cams) < 3:
        return []
    centres = torch.stack([c.center for c in cams])
    steps = (centres[1:] - centres[:-1]).norm(dim=1)
    limit = factor * steps.median()
    return [f"{cams[i].name} -> {cams[i + 1].name}" for i in torch.where(steps > limit)[0].tolist()]


def draw_camera_map(model, path: Path, size: int = 640) -> Path:
    """Top-down map: sparse points in grey, camera positions in order (blue to red), each with a
    short line showing where it looks. A clean capture is a smooth path around the subject."""
    cams = model.to_cameras()
    centres = torch.stack([c.center for c in cams]).double()
    looks = torch.stack([c.R[2] for c in cams]).double()       # camera z axis = viewing direction
    pts = torch.from_numpy(model.xyz).double()
    pts = pts[torch.randperm(len(pts))[:20000]]

    # View from "above": the plane that best fits the camera centres (two largest PCA axes).
    mean = centres.mean(0)
    _, _, V = torch.linalg.svd(centres - mean, full_matrices=False)
    axes = V[:2].T
    c2, p2, l2 = (centres - mean) @ axes, (pts - mean) @ axes, looks @ axes
    extent = 1.3 * c2.abs().max().item() + 1e-9                # frame the cameras, crop far points
    to_px = lambda xy: ((xy / extent) * 0.5 + 0.5) * (size - 1)

    img = Image.new("RGB", (size, size), (255, 255, 255))
    d = ImageDraw.Draw(img)
    for x, y in to_px(p2).tolist():
        if 0 <= x < size and 0 <= y < size:
            d.point((x, y), fill=(170, 170, 170))
    cpx = to_px(c2).tolist()
    for i in range(len(cpx) - 1):
        d.line([tuple(cpx[i]), tuple(cpx[i + 1])], fill=(210, 210, 230))
    arrow = 0.06 * size
    for i, ((x, y), (lx, ly)) in enumerate(zip(cpx, l2.tolist())):
        t = i / max(1, len(cpx) - 1)
        col = (int(255 * t), 60, int(255 * (1 - t)))
        n = max((lx * lx + ly * ly) ** 0.5, 1e-9)
        d.line([(x, y), (x + arrow * lx / n, y + arrow * ly / n)], fill=col)
        d.ellipse([x - 3, y - 3, x + 3, y + 3], fill=col)
    d.text((8, 8), f"{len(cams)} cameras (blue = first, red = last), grey = sparse points", fill=(0, 0, 0))
    path.parent.mkdir(parents=True, exist_ok=True)
    img.save(path)
    return path


def print_report(report: dict) -> None:
    print(f"Images: {report['num_images']} in {report['image_folder']}")
    for k in ("resolutions", "sharpness_median", "colmap", "overlays", "camera_map"):
        if k in report:
            print(f"  {k}: {report[k]}")
    if report["warnings"]:
        print("Warnings:")
        for w in report["warnings"]:
            print(f"  - {w}")
    else:
        print("No problems found.")


def main():
    ap = argparse.ArgumentParser(description="Check a capture for splatting.")
    ap.add_argument("scene")
    ap.add_argument("--images", default=None, help="image subfolder, e.g. images_4")
    ap.add_argument("--out", default="outputs/capture_check")
    args = ap.parse_args()
    print_report(check_capture(args.scene, args.images, args.out))


if __name__ == "__main__":
    main()
