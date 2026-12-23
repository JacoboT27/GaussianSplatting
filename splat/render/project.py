"""Step 1 of rendering: project each 3D Gaussian to a 2D Gaussian (an ellipse) on the image.

The centre is easy: transform it to camera space and apply the pinhole formula.

The shape is the interesting part. Perspective projection is not linear, so a 3D Gaussian does
not project exactly to a 2D Gaussian. EWA splatting (Zwicker et al., 2001) approximates the
projection near the Gaussian's centre by its first-order Taylor expansion, i.e. by its Jacobian J.
A linear map of a Gaussian *is* a Gaussian, so the 2D covariance is

    Sigma_2D = J  W  Sigma_3D  W^T  J^T

where W is the world->camera rotation and J is the 2x3 Jacobian of (x, y, z) -> (u, v):

    J = [[fx/z,   0,    -fx*x/z^2],
         [  0,  fy/z,   -fy*y/z^2]]

To draw the ellipse we need the inverse of Sigma_2D (the "conic"): the Gaussian's weight at
pixel offset d from its centre is  exp(-0.5 * d^T Sigma_2D^-1 d).
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import Tensor

from ..camera import Camera


@dataclass
class Projected:
    means2d: Tensor   # (N, 2) pixel coordinates of the centres
    depths: Tensor    # (N,)   camera-space z, used for sorting
    conics: Tensor    # (N, 3) upper triangle (a, b, c) of the inverse 2D covariance [[a, b], [b, c]]
    radii: Tensor     # (N,)   pixel radius that covers 3 standard deviations (0 = culled)
    opacity_scale: Tensor  # (N,) antialiasing compensation, multiplies the opacity (1 if off)


def project_gaussians(means: Tensor, covs3d: Tensor, cam: Camera, near: float = 0.01,
                      blur: float = 0.3, antialiased: bool = True) -> Projected:
    """Project N Gaussians into `cam`.

    blur: a small isotropic 2D variance (in pixels^2) added to every projected Gaussian, so that
          no splat is thinner than about a pixel. The original 3DGS adds 0.3.
    antialiased: if True, also scale the opacity down by how much `blur` enlarged the splat
          (the "2D Mip filter" of Mip-Splatting, used by gsplat's antialiased mode). Without it,
          tiny far-away Gaussians become too bright when viewed from a different distance.
    """
    R, t = cam.R.to(means), cam.t.to(means)
    p = means @ R.T + t                       # camera-space centres
    x, y, z = p.unbind(-1)
    in_front = z > near
    z_safe = torch.where(in_front, z, torch.ones_like(z))

    u = cam.fx * x / z_safe + cam.cx
    v = cam.fy * y / z_safe + cam.cy
    means2d = torch.stack([u, v], dim=-1)

    # Clamp x/z, y/z a bit outside the field of view before building J. Gaussians far off-screen
    # would otherwise get huge, unstable Jacobians (same trick as the original implementation).
    lim_x = 1.3 * 0.5 * cam.width / cam.fx
    lim_y = 1.3 * 0.5 * cam.height / cam.fy
    tx = torch.clamp(x / z_safe, -lim_x, lim_x) * z_safe
    ty = torch.clamp(y / z_safe, -lim_y, lim_y) * z_safe

    zeros = torch.zeros_like(z_safe)
    J = torch.stack([
        cam.fx / z_safe, zeros, -cam.fx * tx / z_safe**2,
        zeros, cam.fy / z_safe, -cam.fy * ty / z_safe**2,
    ], dim=-1).reshape(-1, 2, 3)

    cov_cam = R @ covs3d @ R.T                # rotate the covariance into camera space
    cov2d = J @ cov_cam @ J.transpose(1, 2)   # (N, 2, 2)

    a, b, c = cov2d[:, 0, 0], cov2d[:, 0, 1], cov2d[:, 1, 1]
    det_raw = a * c - b * b
    a, c = a + blur, c + blur
    det = a * c - b * b

    if antialiased:
        # clamp above 0: the gradient of sqrt at exactly 0 is infinite (edge-on flat Gaussians)
        opacity_scale = torch.sqrt(torch.clamp_min(det_raw / det.clamp_min(1e-12), 1e-12))
    else:
        opacity_scale = torch.ones_like(det)

    valid = in_front & (det > 1e-12)
    det_safe = torch.where(valid, det, torch.ones_like(det))
    conics = torch.stack([c / det_safe, -b / det_safe, a / det_safe], dim=-1)

    # Largest eigenvalue of the 2D covariance -> radius of the 3-sigma circle.
    mid = 0.5 * (a + c)
    lam = mid + torch.sqrt(torch.clamp_min(mid * mid - det, 0.1))
    radii = torch.ceil(3.0 * torch.sqrt(lam)).detach()

    # Cull Gaussians behind the camera or whose circle misses the image completely.
    on_screen = ((u + radii > 0) & (u - radii < cam.width) &
                 (v + radii > 0) & (v - radii < cam.height))
    radii = torch.where(valid & on_screen, radii, torch.zeros_like(radii))

    return Projected(means2d, z, conics, radii, opacity_scale)
