"""Gaussian splatting from scratch: images or a video in, a 3D scene (.ply) out.

    python main.py <folder of images | scene folder | video file> [--out outputs/my_scene]

Pipeline (see README.md for the concepts behind each stage):
    1. input      video -> sharp frames, or a folder of photos
    2. check      capture quality report (count, blur, resolution, COLMAP registration)
    3. poses      COLMAP structure-from-motion -> cameras + sparse points, undistorted,
                  then a pose check (camera map, points drawn on photos)
    4. train      examples/05_train_mcmc.py on the posed scene, with an image size and a step
                  count picked from the data; the scene ends up in <out>/scene.ply
    5. labels     only with --object-detection or --segment: Mask2Former names what is in the
                  photos, and the photos vote on every Gaussian (splat/semantics/vote.py)
    6. view       the scenes open in browser windows you can rotate; --no-view skips this

    python main.py my_video.mp4 --object-detection              also show the labelled scene
    python main.py my_video.mp4 --segment bottle "wine glass"   also show only those objects

If the pose check finds a serious problem (cameras COLMAP could not place, or a jump in the
camera path) it stops before training and says why; --train-anyway overrides that.
--poses-only stops after the poses. A second run reuses what is already there: the frames, the poses, the
trained scene if the training settings are the same (--retrain overrides that), and the labels.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import torch

from splat.capture.check import check_capture, print_report
from splat.io.colmap import find_sparse_dir, read_model
from splat.io.frames import extract_frames, is_video, list_images
from splat.io.ply import load_ply, save_ply
from splat.semantics.segment import MODEL, class_names, find_classes, segment_colour
from splat.semantics.vote import class_colours, keep_classes, label_scene
from splat.viewer import View, show, viewer_available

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
    ap.add_argument("--retrain", action="store_true", help="train again even if this scene is already trained")
    ap.add_argument("--object-detection", action="store_true",
                    help="label the objects in the 3D scene, and show the labelled scene too")
    ap.add_argument("--segment", nargs="+", metavar="CLASS", default=None,
                    help="keep only these classes, e.g. --segment bottle cardboard \"dining table\"")
    ap.add_argument("--label-model", default=None,
                    help="another Mask2Former COCO-panoptic model from Hugging Face, e.g. the tiny one")
    ap.add_argument("--no-view", action="store_true", help="do not open the 3D windows at the end")
    args = ap.parse_args(argv)
    if args.segment:                                            # also accept --segment bottle,cardboard
        args.segment = [name for part in args.segment for name in part.split(",") if name.strip()]
    return args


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
    wants_labels = args.object_detection or bool(args.segment)
    wanted: list[int] = []
    if wants_labels:                      # find typos and missing packages now, not after the training
        try:
            names = class_names(args.label_model or MODEL)
            import scipy  # noqa: F401  (Mask2Former needs it)
            wanted = find_classes(args.segment or [], names)
        except ImportError as e:
            print(f"Labels need two more packages: pip install transformers scipy  ({e})")
            return 1
        except (ValueError, OSError) as e:                          # OSError: could not download
            print(e)
            return 1
    if not args.no_view and not viewer_available():
        print("The 3D windows need one more package: pip install viser  (continuing without them)")
        args.no_view = True
    total = 6 if wants_labels else 5
    out = Path(args.out) if args.out else Path("outputs") / src.stem
    out.mkdir(parents=True, exist_ok=True)

    # 1. input -------------------------------------------------------------------------------
    if src.is_file():
        if not is_video(src):
            print(f"{src} is a file but not a video I recognise (.mp4, .mov, ...).")
            return 1
        scene, images_subdir = out / "scene", "images"
        if (out / "pose_report.json").exists() and (scene / images_subdir).is_dir():
            print(f"[1/{total}] Reusing the frames from an earlier run in {scene / images_subdir}")
        else:
            print(f"[1/{total}] Extracting about {args.frames} sharp frames from {src.name} ...")
            frames = extract_frames(src, scene / images_subdir, target_frames=args.frames)
            print(f"      kept {len(frames)} frames in {scene / images_subdir}")
    else:
        scene, images_subdir = src, args.images
        print(f"[1/{total}] Using images from {src}")

    # 2. check -------------------------------------------------------------------------------
    print(f"[2/{total}] Checking the capture ...")
    report = check_capture(scene, images_subdir, out / "capture_check")
    print_report(report)
    (out / "capture_report.json").write_text(json.dumps(report, indent=2))
    if args.check_only:
        return 0

    # 3. poses -------------------------------------------------------------------------------
    posed = out / "posed"
    if find_sparse_dir(scene) is not None:
        print(f"[3/{total}] Found COLMAP poses in {find_sparse_dir(scene)}")
        images_subdir = images_subdir or pick_image_folder(scene)
    else:
        if find_sparse_dir(posed) is not None and (out / "pose_report.json").exists():
            print(f"[3/{total}] Reusing the camera poses from an earlier run in {posed}")
            report = json.loads((out / "pose_report.json").read_text())
        else:
            from splat.io.sfm import run_sfm
            sequential = src.is_file() if args.matcher == "auto" else args.matcher == "sequential"
            print(f"[3/{total}] Camera poses with COLMAP ({'sequential' if sequential else 'exhaustive'} matching) ...")
            run_sfm(scene / (images_subdir or ""), posed, sequential=sequential, use_gpu=args.colmap_gpu)
            print("      Checking the poses ...")
            report = check_capture(posed, "images", out / "pose_check")
            print_report(report)
            (out / "pose_report.json").write_text(json.dumps(report, indent=2))
        scene, images_subdir = posed, pick_image_folder(posed)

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
    # The settings that change the result. The backend is not one of them: both train the same model.
    settings = {"scene": str(scene.resolve()), "images": images_subdir, "steps": steps,
                "max_gaussians": args.max_gaussians}
    done_file, ply = train_dir / "settings.json", out / "scene.ply"
    if not args.retrain and ply.exists() and read_json(done_file) == settings:
        print(f"[4/{total}] Reusing the scene already trained with these settings (--retrain to train again)")
    else:
        if n_points >= args.max_gaussians:
            growth = f"starting from {args.max_gaussians:,} of the {n_points:,} COLMAP points"
        else:
            growth = (f"{n_points:,} COLMAP points growing to {args.max_gaussians:,} Gaussians "
                      f"by about step {min(cap_step, steps):,}")
        print(f"[4/{total}] Training: {images_subdir}, {steps} steps, {growth}")
        print(f"      (same as: {shown})", flush=True)
        env = {**os.environ, "PYTHONUNBUFFERED": "1"}        # progress lines appear as they happen
        result = subprocess.run(cmd, env=env)
        if result.returncode != 0:
            print(f"Training failed (exit code {result.returncode}).")
            return result.returncode
        shutil.copyfile(train_dir / "scene.ply", ply)
        done_file.write_text(json.dumps(settings))
    print(f"      {ply}  (test views, fly-through and log in {train_dir})")

    gaussians = load_ply(ply)[0]
    views = [View("Scene", gaussians)]

    # 5. labels ------------------------------------------------------------------------------
    if wants_labels:
        print(f"[5/{total}] Labels")
        label, classes = get_labels(args, ply, scene, images_subdir, out / "labels")
        if args.object_detection:
            colours = class_colours(label, list(classes))
            views.append(View("Labelled scene", gaussians, colours.numpy(),
                              [(name, segment_colour(i)) for i, name in enumerate(classes.values())]))
        if wanted:
            missing = [names[c] for c in wanted if c not in classes]
            if missing:
                print(f"      Not in this scene: {', '.join(missing)}. "
                      f"Found: {', '.join(classes.values()) or 'nothing'}.")
            wanted = [c for c in wanted if c in classes]
        if wanted:
            only = keep_classes(gaussians, label, wanted)
            title = " + ".join(names[c] for c in wanted)
            only_ply = out / f"only_{'_'.join(names[c].replace(' ', '-') for c in wanted)}.ply"
            save_ply(only, only_ply)
            print(f"      Kept {len(only):,} of {len(gaussians):,} Gaussians ({title}): {only_ply}")
            views.append(View(f"Only {title}", only))

    # 6. view --------------------------------------------------------------------------------
    print(f"[{total}/{total}] Done, everything is in {out}")
    if not args.no_view:
        show(views, read_model(find_sparse_dir(scene)).to_cameras())
    return 0


def read_json(path: Path) -> dict | None:
    return json.loads(path.read_text()) if path.exists() else None


def get_labels(args, ply: Path, scene: Path, images_subdir: str, out: Path):
    """The class of every Gaussian and the class names, from an earlier run if it still fits."""
    model = args.label_model or MODEL
    done_file, labelled = out / "settings.json", out / "scene_labels.ply"
    done = read_json(done_file)
    if done and done["model"] == model and labelled.exists() \
            and labelled.stat().st_mtime >= ply.stat().st_mtime:
        print(f"      Reusing the labels in {out}")
        label = torch.from_numpy(load_ply(labelled)[1]["label"]).long()
        return label, {int(c): name for c, name in done["classes"].items()}
    label, classes = label_scene(ply, scene, out, images_subdir, model_name=model, backend=args.backend)
    done_file.write_text(json.dumps({"model": model, "classes": classes}))
    return label, classes


if __name__ == "__main__":
    sys.exit(main())
