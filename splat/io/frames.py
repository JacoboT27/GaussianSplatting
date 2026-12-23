"""Turn a video into a set of sharp still frames.

A phone video at 30 fps has far more frames than we need, and many are motion-blurred.
We extract frames at a higher rate than we want to keep (with ffmpeg), score each one for
sharpness, and keep only the sharpest frame in every group of consecutive frames. That gives
evenly spread viewpoints without the blurry ones.

Sharpness = variance of the Laplacian: the Laplacian responds to edges, and a blurry image has
weak edges, so its Laplacian has low variance.
"""

from __future__ import annotations

import json
import shutil
import subprocess
import tempfile
from pathlib import Path

import numpy as np
from PIL import Image

VIDEO_EXTS = {".mp4", ".mov", ".m4v", ".avi", ".mkv", ".webm"}
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".JPG", ".JPEG", ".PNG"}


def is_video(path: str | Path) -> bool:
    return Path(path).suffix.lower() in VIDEO_EXTS


def list_images(folder: str | Path) -> list[Path]:
    return sorted(p for p in Path(folder).iterdir() if p.suffix in IMAGE_EXTS)


def sharpness(path: str | Path, size: int = 512) -> float:
    """Variance of the Laplacian of a downscaled grayscale copy."""
    img = Image.open(path).convert("L")
    img.thumbnail((size, size))
    g = np.asarray(img, dtype=np.float32)
    lap = (-4 * g[1:-1, 1:-1] + g[:-2, 1:-1] + g[2:, 1:-1] + g[1:-1, :-2] + g[1:-1, 2:])
    return float(lap.var())


def _ffmpeg() -> str:
    exe = shutil.which("ffmpeg")
    if exe is None:
        raise RuntimeError("ffmpeg was not found on PATH. Install it (conda install ffmpeg, "
                           "apt install ffmpeg, or winget install ffmpeg) and try again.")
    return exe


def video_duration(video: str | Path) -> float:
    probe = shutil.which("ffprobe")
    if probe is None:
        return 0.0
    out = subprocess.run([probe, "-v", "error", "-show_entries", "format=duration", "-of", "json",
                          str(video)], capture_output=True, text=True, check=True).stdout
    return float(json.loads(out)["format"]["duration"])


def video_fps(video: str | Path) -> float:
    probe = shutil.which("ffprobe")
    if probe is None:
        return 0.0
    out = subprocess.run([probe, "-v", "error", "-select_streams", "v:0", "-show_entries",
                          "stream=avg_frame_rate", "-of", "json", str(video)],
                         capture_output=True, text=True, check=True).stdout
    num, _, den = json.loads(out)["streams"][0]["avg_frame_rate"].partition("/")
    return float(num) / float(den or 1) if float(den or 1) else 0.0


def extract_frames(video: str | Path, out_dir: str | Path, target_frames: int = 200,
                   oversample: int = 3, max_size: int = 1600) -> list[Path]:
    """Extract about `target_frames` sharp frames from `video` into `out_dir`.

    oversample: extract this many candidates per kept frame and keep the sharpest of each group.
    max_size:   longest image side; larger frames are downscaled (training rarely needs more).
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    duration = video_duration(video)
    fps = (target_frames * oversample / duration) if duration > 0 else 6.0
    source_fps = video_fps(video)
    if source_fps > 0:
        # asking ffmpeg for more frames than the video has would duplicate frames, and two
        # identical frames have no parallax, which confuses structure-from-motion
        fps = min(fps, source_fps)

    with tempfile.TemporaryDirectory() as tmp:
        scale = f"scale='if(gt(iw,ih),min({max_size},iw),-2)':'if(gt(iw,ih),-2,min({max_size},ih))'"
        subprocess.run([_ffmpeg(), "-v", "error", "-i", str(video), "-vf", f"fps={fps:.4f},{scale}",
                        "-q:v", "2", str(Path(tmp) / "%06d.jpg")], check=True)
        candidates = list_images(tmp)
        kept = []
        for i in range(0, len(candidates), oversample):
            group = candidates[i:i + oversample]
            best = max(group, key=sharpness)
            dst = out_dir / f"frame_{len(kept):05d}.jpg"
            shutil.copy(best, dst)
            kept.append(dst)
    return kept
