"""Gaussian splatting from scratch: images or a video in, a 3D scene (.ply) out.

    python main.py <folder of images | scene folder | video file> [--out outputs/my_scene]

Pipeline (see README.md for the concepts behind each stage):
    1. input      video -> sharp frames, or a folder of photos
    2. check      capture quality report (count, blur, resolution, COLMAP registration)
    3. poses      COLMAP structure-from-motion -> cameras + sparse points, undistorted,
                  then a pose check (camera map, points drawn on photos)
    4. train      examples/05_train_mcmc.py on the posed scene, with an image size and a step
                  count picked from the data; the scene ends up in <out>/scene.ply

If the pose check finds a serious problem (cameras COLMAP could not place, or a jump in the
camera path) it stops before training and says why; --train-anyway overrides that.
--poses-only stops after the poses. A second run reuses <out>/posed instead of redoing COLMAP.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

from splat.capture.check import check_capture, print_report
from splat.io.colmap import find_sparse_dir
from splat.io.frames import extract_frames, is_video, list_images

# Training settings main.py suggests. 05_train_mcmc.py starts from the COLMAP points, grows
# the count 5% every 100 steps from step 500, up to --cap, and stops growing at 80% of --steps.
MAX_TRAIN_PIXELS = 0.25e6    # the RTX 5070 runs so far used bonsai images_8 (390x260, ~0.1 MP);
                             # nothing larger has been timed yet, so stay near that size
CAP = 150_000


def pick_image_folder(scene: Path) -> str:
    """Largest of images, images_2, images_4, images_8 whose photos fit MAX_TRAIN_PIXELS."""
    from PIL import Image
    for name in ("images", "images_2", "images_4", "images_8"):
        files = list_images(scene / name) if (scene / name).is_dir() else []
        if files:
            with Image.open(files[0]) as im:
                if im.width * im.height <= MAX_TRAIN_PIXELS:
                    return name
    return "images_8"


def suggest_steps(n_points: int, cap: int = CAP) -> tuple[int, int]:
    """Enough steps for the Gaussian count to reach the cap before growth stops.
    Returns (steps, the step where the cap is reached)."""
    import math
    grow_rounds = max(0, math.ceil(math.log(cap / max(n_points, 1)) / math.log(1.05)))
    cap_step = 500 + 100 * grow_rounds
    needed = cap_step / 0.8                           # growth must finish by 80% of the steps
    return max(2000, int(math.ceil(needed / 1000) * 1000)), cap_step


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("input", help="a video file, a folder of photos, or a scene folder (images/ + sparse/0)")
    ap.add_argument("--out", default=None, help="output folder (default: outputs/<input name>)")
    ap.add_argument("--images", default=None,
                    help="image subfolder inside a scene folder, e.g. images_4 for Mip-NeRF 360")
    ap.add_argument("--frames", type=int, default=200, help="frames to keep from a video")
    ap.add_argument("--check-only", action="store_true", help="stop after the capture check")
    ap.add_argument("--matcher", choices=["auto", "sequential", "exhaustive"], default="auto",
                    help="COLMAP matching: sequential for video frames (default for videos), "
                         "exhaustive for loose photos (default for folders)")
    ap.add_argument("--colmap-gpu", action="store_true",
                    help="run SIFT on the GPU (only if your pycolmap build has CUDA; the pip wheels do not)")
    ap.add_argument("--poses-only", action="store_true", help="stop after the camera poses and the pose check")
    ap.add_argument("--train-anyway", action="store_true",
                    help="train even if the pose check found a serious problem")
    ap.add_argument("--steps", type=int, default=None, help="training steps (default: picked from the point count)")
    ap.add_argument("--backend", choices=["torch", "gsplat"], default="torch",
                    help="renderer for training: ours (default) or gsplat's CUDA kernels, much faster")
    ap.add_argument("--max-gaussians", type=int, default=CAP, help="cap on the number of Gaussians")
    return ap.parse_args(argv)


def serious_problems(report: dict) -> list[str]:
    """Pose-check findings that would ruin training. A few blurry frames are not one of them."""
    colmap = report.get("colmap") or {}
    problems = []
    if isinstance(colmap, dict) and "registration_rate" in colmap:
        if colmap["registration_rate"] < 0.9:
            problems.append(f"COLMAP placed only {colmap['registration_rate']:.0%} of the images")
        if colmap.get("camera_path_jumps"):
            problems.append(f"the camera path jumps at {', '.join(colmap['camera_path_jumps'])}")
    return problems


def main(argv=None) -> int:
    args = parse_args(argv)
    src = Path(args.input)
    if not src.exists():
        print(f"Input not found: {src}")
        return 1
    out = Path(args.out) if args.out else Path("outputs") / src.stem
    out.mkdir(parents=True, exist_ok=True)

    # 1. input -------------------------------------------------------------------------------
    if src.is_file():
        if not is_video(src):
            print(f"{src} is a file but not a video I recognise (.mp4, .mov, ...).")
            return 1
        scene, images_subdir = out / "scene", "images"
        print(f"[1/5] Extracting about {args.frames} sharp frames from {src.name} ...")
        frames = extract_frames(src, scene / images_subdir, target_frames=args.frames)
        print(f"      kept {len(frames)} frames in {scene / images_subdir}")
    else:
        scene, images_subdir = src, args.images
        print(f"[1/5] Using images from {src}")

    # 2. check -------------------------------------------------------------------------------
    print("[2/5] Checking the capture ...")
    report = check_capture(scene, images_subdir, out / "capture_check")
    print_report(report)
    (out / "capture_report.json").write_text(json.dumps(report, indent=2))
    if args.check_only:
        return 0

    # 3. poses -------------------------------------------------------------------------------
    posed = out / "posed"
    if find_sparse_dir(scene) is not None:
        print(f"[3/5] Found COLMAP poses in {find_sparse_dir(scene)}")
        images_subdir = images_subdir or pick_image_folder(scene)
    else:
        if find_sparse_dir(posed) is not None and (out / "pose_report.json").exists():
            print(f"[3/5] Reusing the camera poses from an earlier run in {posed}")
            report = json.loads((out / "pose_report.json").read_text())
        else:
            from splat.io.sfm import run_sfm
            sequential = src.is_file() if args.matcher == "auto" else args.matcher == "sequential"
            print(f"[3/5] Camera poses with COLMAP ({'sequential' if sequential else 'exhaustive'} matching) ...")
            run_sfm(scene / (images_subdir or ""), posed, sequential=sequential, use_gpu=args.colmap_gpu)
            print("      Checking the poses ...")
            report = check_capture(posed, "images", out / "pose_check")
            print_report(report)
            (out / "pose_report.json").write_text(json.dumps(report, indent=2))
        scene, images_subdir = posed, pick_image_folder(posed)

    from splat.io.colmap import read_model
    n_points = int(read_model(find_sparse_dir(scene)).xyz.shape[0])
    steps, cap_step = suggest_steps(n_points, args.max_gaussians)
    steps = args.steps or steps
    train_dir = out / "train"
    cmd = [sys.executable, str(Path(__file__).parent / "examples" / "05_train_mcmc.py"), str(scene),
           "--images", images_subdir, "--steps", str(steps), "--out", str(train_dir),
           "--cap", str(args.max_gaussians), "--init-points", str(args.max_gaussians),
           "--backend", args.backend]
    shown = f'python examples/05_train_mcmc.py "{scene}" --images {images_subdir} --steps {steps}' + (
        " --backend gsplat" if args.backend == "gsplat" else "")

    problems = serious_problems(report)
    if args.poses_only or (problems and not args.train_anyway):
        for p in problems:
            print(f"      Problem: {p}.")
        if problems:
            print("      Training would give a broken scene, so I stopped. Look at camera_map.png in\n"
                  f"      {out / 'pose_check'}, re-film or try --matcher exhaustive, or train anyway with\n"
                  "      --train-anyway.")
        print(f"      To train these poses later: {shown}")
        return 0 if args.poses_only else 2

    # 4. train -------------------------------------------------------------------------------
    if n_points >= args.max_gaussians:
        growth = f"starting from {args.max_gaussians:,} of the {n_points:,} COLMAP points"
    else:
        growth = (f"{n_points:,} COLMAP points growing to {args.max_gaussians:,} Gaussians "
                  f"by about step {min(cap_step, steps):,}")
    print(f"[4/5] Training: {images_subdir}, {steps} steps, {growth}")
    print(f"      (same as: {shown})", flush=True)
    env = {**os.environ, "PYTHONUNBUFFERED": "1"}        # progress lines appear as they happen
    result = subprocess.run(cmd, env=env)
    if result.returncode != 0:
        print(f"Training failed (exit code {result.returncode}).")
        return result.returncode

    # 5. export ------------------------------------------------------------------------------
    shutil.copy2(train_dir / "scene.ply", out / "scene.ply")
    print(f"[5/5] Done: {out / 'scene.ply'}  (test views, fly-through and log in {train_dir})")
    return 0

if __name__ == "__main__":
    sys.exit(main())
