"""Camera poses from photos: structure-from-motion with COLMAP (through pycolmap).

Training needs to know, for every photo, where the camera was and which way it pointed. COLMAP
works this out from the photos alone, in four stages:

  1. features   find a few thousand distinctive points (SIFT) in every photo
  2. matching   find the same points in pairs of photos. For a video we only compare each frame
                with its next few neighbours ("sequential"); for loose photos, every pair
                ("exhaustive"), which is slower but makes no assumption about order
  3. mapping    start from two well-matched photos, triangulate their shared points in 3D, then
                add photos one by one, solving each new camera's pose from points already in 3D,
                and refine everything together (bundle adjustment). Output: poses, focal length,
                lens distortion and a sparse 3D point cloud: the same sparse/0 we read for
                Mip-NeRF 360
  4. undistort  real lenses bend straight lines. Our renderer assumes a perfect pinhole camera,
                so we resample the photos to remove the distortion. Afterwards the camera model
                is PINHOLE and splat.io.colmap reads it directly

We use COLMAP for this rather than writing it: structure-from-motion is a field of its own,
and this is what the 3DGS paper and nearly every follow-up use.

Output layout (same as a Mip-NeRF 360 scene, so steps 7 and 8 train on it unchanged):
    <scene>/images/      undistorted photos at the resolution used for matching
    <scene>/images_2/    half resolution
    <scene>/images_4/    quarter resolution (the right size for our pure-PyTorch renderer)
    <scene>/sparse/      cameras.bin, images.bin, points3D.bin
"""

from __future__ import annotations

import shutil
from pathlib import Path

from PIL import Image

from .frames import list_images


def run_sfm(image_dir: str | Path, scene_dir: str | Path, sequential: bool = True,
            max_image_size: int = 1600, use_gpu: bool = False) -> Path:
    """Run COLMAP on `image_dir` and write an undistorted scene to `scene_dir`. Returns scene_dir."""
    import pycolmap  # imported here so the rest of the package works without it

    image_dir, scene_dir = Path(image_dir), Path(scene_dir)
    work = scene_dir / "colmap"
    if work.exists():
        shutil.rmtree(work)
    work.mkdir(parents=True)
    database = work / "database.db"

    # 1. features. One shared camera for all photos (same phone, same zoom); OPENCV = pinhole
    #    plus radial and tangential lens distortion, which suits phone cameras.
    reader = pycolmap.ImageReaderOptions()
    reader.camera_model = "OPENCV"
    extraction = pycolmap.FeatureExtractionOptions()
    extraction.max_image_size = max_image_size
    extraction.use_gpu = use_gpu
    print(f"  [poses 1/4] SIFT features in {len(list_images(image_dir))} images ...", flush=True)
    pycolmap.extract_features(database, image_dir, camera_mode=pycolmap.CameraMode.SINGLE,
                              reader_options=reader, extraction_options=extraction)

    # 2. matching
    matching = pycolmap.FeatureMatchingOptions()
    matching.use_gpu = use_gpu
    if sequential:
        pairing = pycolmap.SequentialPairingOptions()
        pairing.overlap = 15          # compare each frame with the next 15
        pairing.quadratic_overlap = True   # ... plus frames 2, 4, 8, 16, ... ahead, for loops
        print("  [poses 2/4] matching each frame with its neighbours ...", flush=True)
        pycolmap.match_sequential(database, matching_options=matching, pairing_options=pairing)
    else:
        print("  [poses 2/4] matching every pair of images ...", flush=True)
        pycolmap.match_exhaustive(database, matching_options=matching)

    # 3. mapping: may return several disconnected pieces; keep the one with the most photos
    print("  [poses 3/4] incremental mapping (the slow part) ...", flush=True)
    maps = pycolmap.incremental_mapping(database, image_dir, work / "sparse")
    if not maps:
        raise RuntimeError("COLMAP could not reconstruct the scene. Usually too little overlap "
                           "between photos, or too little texture. See docs/capture.md.")
    best = max(maps, key=lambda k: maps[k].num_reg_images())
    rec = maps[best]
    print(f"      placed {rec.num_reg_images()} of {len(list_images(image_dir))} images, "
          f"{rec.num_points3D()} 3D points" + (f" ({len(maps)} separate pieces, kept the largest)"
                                               if len(maps) > 1 else ""), flush=True)

    # 4. undistort into scene_dir/images + scene_dir/sparse
    print("  [poses 4/4] undistorting ...", flush=True)
    for sub in ("images", "sparse"):
        if (scene_dir / sub).exists():
            shutil.rmtree(scene_dir / sub)
    pycolmap.undistort_images(scene_dir, work / "sparse" / str(best), image_dir)
    for extra in ("stereo", "run-colmap-geometric.sh", "run-colmap-photometric.sh"):
        p = scene_dir / extra
        if p.is_dir():
            shutil.rmtree(p)
        elif p.exists():
            p.unlink()

    make_downscaled(scene_dir / "images", factors=(2, 4))
    return scene_dir


def make_downscaled(image_dir: Path, factors=(2, 4)) -> None:
    """Write images_2, images_4, ... next to `image_dir` (Mip-NeRF 360 naming)."""
    for f in factors:
        out = image_dir.parent / f"images_{f}"
        out.mkdir(exist_ok=True)
        for p in list_images(image_dir):
            im = Image.open(p)
            im.resize((max(1, round(im.width / f)), max(1, round(im.height / f))),
                      Image.LANCZOS).save(out / p.name, quality=95)
