"""Pinhole cameras.

Convention (same as OpenCV and COLMAP):
    camera x points right, y points down, z points forward (into the scene).

A camera is described by
    * extrinsics: a rotation R and translation t that map a world point to camera space,
          p_cam = R @ p_world + t
    * intrinsics: focal lengths (fx, fy) and principal point (cx, cy) in pixels, that map a
      camera-space point to a pixel,
          u = fx * x / z + cx,   v = fy * y / z + cy
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
from torch import Tensor


@dataclass
class Camera:
    R: Tensor  # (3, 3) world -> camera rotation
    t: Tensor  # (3,)   world -> camera translation
    fx: float
    fy: float
    cx: float
    cy: float
    width: int
    height: int
    name: str = ""

    @property
    def center(self) -> Tensor:
        """Camera position in world space: solve R @ c + t = 0."""
        return -self.R.T @ self.t

    @property
    def viewmat(self) -> Tensor:
        """4x4 world -> camera matrix."""
        m = torch.eye(4, dtype=self.R.dtype, device=self.R.device)
        m[:3, :3] = self.R
        m[:3, 3] = self.t
        return m

    @property
    def K(self) -> Tensor:
        """3x3 intrinsics matrix."""
        return torch.tensor(
            [[self.fx, 0.0, self.cx], [0.0, self.fy, self.cy], [0.0, 0.0, 1.0]],
            dtype=self.R.dtype,
            device=self.R.device,
        )

    def to(self, device: torch.device | str) -> "Camera":
        return Camera(self.R.to(device), self.t.to(device), self.fx, self.fy, self.cx, self.cy,
                      self.width, self.height, self.name)

    def scaled(self, factor: float) -> "Camera":
        """Same camera for an image resized by `factor` (e.g. 0.5 for half resolution)."""
        return Camera(self.R, self.t, self.fx * factor, self.fy * factor, self.cx * factor,
                      self.cy * factor, round(self.width * factor), round(self.height * factor),
                      self.name)

    @staticmethod
    def look_at(eye, target, up=(0.0, -1.0, 0.0), width: int = 256, height: int = 256,
                fov_deg: float = 60.0, name: str = "") -> "Camera":
        """Build a camera at `eye` looking at `target`.

        `up` is the world direction that should appear *up* in the image. Because image y points
        down, the camera's y axis is the opposite of `up`.
        """
        eye_t = torch.as_tensor(eye, dtype=torch.float32)
        target_t = torch.as_tensor(target, dtype=torch.float32)
        up_t = torch.as_tensor(up, dtype=torch.float32)

        z = target_t - eye_t
        z = z / z.norm()                      # forward
        x = torch.linalg.cross(-up_t, z)      # right = down x forward
        x = x / x.norm()
        y = torch.linalg.cross(z, x)          # down
        R = torch.stack([x, y, z])            # rows are the camera axes in world coordinates
        t = -R @ eye_t

        f = 0.5 * width / math.tan(math.radians(fov_deg) / 2)
        return Camera(R, t, f, f, width / 2, height / 2, width, height, name)
