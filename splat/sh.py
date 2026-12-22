"""Spherical harmonics (SH): colour that depends on the viewing direction.

A plain point has one colour. Real surfaces look different from different angles (shine,
reflections), so each Gaussian stores a small function on the sphere instead: for a unit view
direction d it returns an RGB colour

    colour(d) = sum_k  c_k * Y_k(d)  + 0.5

where Y_k are the real spherical-harmonic basis functions and c_k are learned RGB coefficients.
Degree 0 has 1 basis function (a constant colour), degree 1 adds 3, degree 2 adds 5, degree 3
adds 7: 16 coefficients x 3 colour channels = 48 numbers per Gaussian at degree 3.

The constants below are the standard normalisation factors used by the original 3DGS code, so
our .ply files are interchangeable with other viewers.
"""

from __future__ import annotations

import torch
from torch import Tensor

C0 = 0.28209479177387814
C1 = 0.4886025119029199
C2 = (1.0925484305920792, -1.0925484305920792, 0.31539156525252005,
      -1.0925484305920792, 0.5462742152960396)
C3 = (-0.5900435899266435, 2.890611442640554, -0.4570457994644658, 0.3731763325901154,
      -0.4570457994644658, 1.445305721320277, -0.5900435899266435)


def num_sh_coeffs(degree: int) -> int:
    return (degree + 1) ** 2


def rgb_to_sh(rgb: Tensor) -> Tensor:
    """Degree-0 coefficient that reproduces a constant colour."""
    return (rgb - 0.5) / C0


def sh_to_rgb(sh0: Tensor) -> Tensor:
    return sh0 * C0 + 0.5


def eval_sh(degree: int, coeffs: Tensor, dirs: Tensor) -> Tensor:
    """Evaluate SH colour.

    coeffs: (N, K, 3) with K >= (degree+1)^2
    dirs:   (N, 3) unit vectors from the camera to each Gaussian
    returns (N, 3) RGB, clamped to be non-negative
    """
    result = C0 * coeffs[:, 0]
    if degree > 0:
        x, y, z = dirs[:, 0:1], dirs[:, 1:2], dirs[:, 2:3]
        result = result - C1 * y * coeffs[:, 1] + C1 * z * coeffs[:, 2] - C1 * x * coeffs[:, 3]
        if degree > 1:
            xx, yy, zz = x * x, y * y, z * z
            xy, yz, xz = x * y, y * z, x * z
            result = (result
                      + C2[0] * xy * coeffs[:, 4]
                      + C2[1] * yz * coeffs[:, 5]
                      + C2[2] * (2.0 * zz - xx - yy) * coeffs[:, 6]
                      + C2[3] * xz * coeffs[:, 7]
                      + C2[4] * (xx - yy) * coeffs[:, 8])
            if degree > 2:
                result = (result
                          + C3[0] * y * (3 * xx - yy) * coeffs[:, 9]
                          + C3[1] * xy * z * coeffs[:, 10]
                          + C3[2] * y * (4 * zz - xx - yy) * coeffs[:, 11]
                          + C3[3] * z * (2 * zz - 3 * xx - 3 * yy) * coeffs[:, 12]
                          + C3[4] * x * (4 * zz - xx - yy) * coeffs[:, 13]
                          + C3[5] * z * (xx - yy) * coeffs[:, 14]
                          + C3[6] * x * (xx - 3 * yy) * coeffs[:, 15])
    return torch.clamp_min(result + 0.5, 0.0)
