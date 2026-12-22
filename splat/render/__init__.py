"""Rendering: Gaussians + camera -> image.

    render(gaussians, camera)  ==  project_gaussians  ->  colours from SH  ->  rasterize
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import Tensor

from ..camera import Camera
from ..gaussians import Gaussians
from ..sh import eval_sh
from .project import Projected, project_gaussians
from .rasterize import rasterize


@dataclass
class RenderOutput:
    image: Tensor       # (H, W, C)
    alpha: Tensor       # (H, W)
    projected: Projected


def render(gaussians: Gaussians, cam: Camera, sh_degree: int | None = None,
           background: Tensor | None = None, features: Tensor | None = None,
           antialiased: bool = True, backend: str = "torch") -> RenderOutput:
    """Render `gaussians` from `cam`.

    features: optional (N, C) per-Gaussian values to blend instead of the SH colour. This is how
              the semantic stage renders feature images with the very same rasterizer.
    backend:  "torch" (ours, readable) or "gsplat" (CUDA kernels, fast; milestone 6).
    """
    if backend != "torch":
        raise NotImplementedError("The gsplat backend arrives in milestone 6.")
    if sh_degree is None:
        sh_degree = gaussians.max_sh_degree

    means = gaussians.means
    proj = project_gaussians(means, gaussians.covariances(), cam, antialiased=antialiased)

    if features is None:
        dirs = means - cam.center.to(means)
        dirs = dirs / dirs.norm(dim=-1, keepdim=True).clamp_min(1e-12)
        features = eval_sh(sh_degree, gaussians.sh, dirs)
    if background is None:
        background = torch.zeros(features.shape[1], device=means.device)

    opacities = gaussians.opacities * proj.opacity_scale
    image, alpha = rasterize(proj.means2d, proj.conics, features, opacities, proj.depths,
                             proj.radii, cam.width, cam.height, background=background)
    return RenderOutput(image, alpha, proj)
