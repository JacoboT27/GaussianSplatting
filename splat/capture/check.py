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

    if out_dir is not None:
        report["overlays"] = [str(p) for p in draw_point_overlays(model, img_dir, Path(out_dir))]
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


def print_report(report: dict) -> None:
    print(f"Images: {report['num_images']} in {report['image_folder']}")
    for k in ("resolutions", "sharpness_median", "colmap", "overlays"):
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
