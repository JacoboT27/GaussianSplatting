"""Read a COLMAP sparse reconstruction (the `sparse/0` folder).

COLMAP (structure-from-motion) gives us three things, one file each:
    cameras.bin   intrinsics: image size, focal length, principal point (+ lens distortion)
    images.bin    extrinsics: for every photo, the rotation and translation world -> camera
    points3D.bin  a sparse point cloud of matched features, with colours

We read the binary format directly with `struct`; the layout is documented at
https://colmap.github.io/format.html. Rotations are stored as quaternions (w, x, y, z) and use
the same world -> camera convention as `splat.camera.Camera`.
"""

from __future__ import annotations

import struct
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from ..camera import Camera
from ..gaussians import quat_to_rotmat

# model id -> (name, number of parameters)
CAMERA_MODELS = {
    0: ("SIMPLE_PINHOLE", 3), 1: ("PINHOLE", 4), 2: ("SIMPLE_RADIAL", 4), 3: ("RADIAL", 5),
    4: ("OPENCV", 8), 5: ("OPENCV_FISHEYE", 8), 6: ("FULL_OPENCV", 12), 7: ("FOV", 5),
    8: ("SIMPLE_RADIAL_FISHEYE", 4), 9: ("RADIAL_FISHEYE", 5), 10: ("THIN_PRISM_FISHEYE", 12),
}


@dataclass
class ColmapCamera:
    model: str
    width: int
    height: int
    params: np.ndarray

    def intrinsics(self) -> tuple[float, float, float, float]:
        """fx, fy, cx, cy. Distortion parameters, if any, are ignored (see `has_distortion`)."""
        p = self.params
        if self.model in ("SIMPLE_PINHOLE", "SIMPLE_RADIAL", "RADIAL", "SIMPLE_RADIAL_FISHEYE",
                          "RADIAL_FISHEYE", "FOV"):
            return p[0], p[0], p[1], p[2]
        return p[0], p[1], p[2], p[3]

    @property
    def has_distortion(self) -> bool:
        n = {"SIMPLE_PINHOLE": 3, "PINHOLE": 4}.get(self.model)
        return n is None or len(self.params) > n


@dataclass
class ColmapImage:
    qvec: np.ndarray   # (4,) w, x, y, z
    tvec: np.ndarray   # (3,)
    camera_id: int
    name: str


@dataclass
class ColmapModel:
    cameras: dict[int, ColmapCamera]
    images: dict[int, ColmapImage]
    xyz: np.ndarray    # (P, 3)
    rgb: np.ndarray    # (P, 3) uint8
    error: np.ndarray  # (P,) mean reprojection error in pixels

    def to_cameras(self, image_scale: float = 1.0) -> list[Camera]:
        """One `Camera` per registered image, sorted by file name.

        image_scale: use e.g. 0.25 when training on the quarter-resolution `images_4` folder,
        since the COLMAP intrinsics refer to the full-resolution photos.
        """
        cams = []
        for img in sorted(self.images.values(), key=lambda i: i.name):
            c = self.cameras[img.camera_id]
            fx, fy, cx, cy = c.intrinsics()
            R = quat_to_rotmat(torch.tensor(img.qvec, dtype=torch.float32)[None])[0]
            cam = Camera(R, torch.tensor(img.tvec, dtype=torch.float32), float(fx), float(fy),
                         float(cx), float(cy), c.width, c.height, img.name)
            cams.append(cam.scaled(image_scale) if image_scale != 1.0 else cam)
        return cams


def _read(f, fmt: str):
    return struct.unpack("<" + fmt, f.read(struct.calcsize("<" + fmt)))


def read_cameras_bin(path: Path) -> dict[int, ColmapCamera]:
    cams = {}
    with open(path, "rb") as f:
        (n,) = _read(f, "Q")
        for _ in range(n):
            cam_id, model_id, w, h = _read(f, "iiQQ")
            name, n_params = CAMERA_MODELS[model_id]
            cams[cam_id] = ColmapCamera(name, w, h, np.array(_read(f, "d" * n_params)))
    return cams


def read_images_bin(path: Path) -> dict[int, ColmapImage]:
    images = {}
    with open(path, "rb") as f:
        (n,) = _read(f, "Q")
        for _ in range(n):
            image_id, *rest = _read(f, "idddddddi")
            qvec, tvec, cam_id = np.array(rest[0:4]), np.array(rest[4:7]), rest[7]
            name = b""
            while (ch := f.read(1)) != b"\x00":
                name += ch
            (n_pts,) = _read(f, "Q")
            f.seek(n_pts * 24, 1)  # skip the 2D keypoints (x, y, point3D_id): not needed here
            images[image_id] = ColmapImage(qvec, tvec, cam_id, name.decode("utf-8"))
    return images


def read_points3d_bin(path: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    xyz, rgb, err = [], [], []
    with open(path, "rb") as f:
        (n,) = _read(f, "Q")
        for _ in range(n):
            _, x, y, z, r, g, b, e, track_len = _read(f, "QdddBBBdQ")
            f.seek(track_len * 8, 1)  # skip the track (image_id, point2D_idx pairs)
            xyz.append((x, y, z)); rgb.append((r, g, b)); err.append(e)
    return (np.array(xyz, np.float32).reshape(-1, 3), np.array(rgb, np.uint8).reshape(-1, 3),
            np.array(err, np.float32))


def read_model(sparse_dir: str | Path) -> ColmapModel:
    d = Path(sparse_dir)
    if not (d / "cameras.bin").exists():
        raise FileNotFoundError(f"No cameras.bin in {d}. Only COLMAP's binary format is supported "
                                f"(convert text models with `colmap model_converter --output_type BIN`).")
    xyz, rgb, err = read_points3d_bin(d / "points3D.bin")
    return ColmapModel(read_cameras_bin(d / "cameras.bin"), read_images_bin(d / "images.bin"),
                       xyz, rgb, err)


def find_sparse_dir(scene_dir: str | Path) -> Path | None:
    """Look for the usual places a COLMAP model lives inside a scene folder."""
    scene_dir = Path(scene_dir)
    for cand in [scene_dir / "sparse" / "0", scene_dir / "sparse", scene_dir / "colmap" / "sparse" / "0"]:
        if (cand / "cameras.bin").exists():
            return cand
    return None
