"""The same render, done by gsplat's fused CUDA kernels (optional, milestone 6b).

Nothing new is learnt here: gsplat implements the very maths of project.py and rasterize.py
(EWA projection, 0.3 px blur, Mip-Splatting opacity compensation, 16x16 tiles, front-to-back
alpha blending) as hand-written CUDA with hand-written backward passes, instead of letting
PyTorch autograd record every tensor operation. That is where the speed comes from.

Colours are still computed by our own eval_sh, and handed to gsplat as plain per-Gaussian
features. SH is cheap next to rasterization, and this way both backends see exactly the same
colours, and the feature images of the labelling stage work the same way.

Install: see "Optional: gsplat backend" in README.md. Check it with:
    python -m pytest tests/test_gsplat_backend.py
"""

from __future__ import annotations

import torch
from torch import Tensor

from ..camera import Camera
from .project import Projected


def gsplat_available() -> bool:
    try:
        import gsplat  # noqa: F401
    except ImportError:
        return False
    return torch.cuda.is_available()


def rasterize_gsplat(means: Tensor, quats: Tensor, scales: Tensor, opacities: Tensor,
                     features: Tensor, cam: Camera, background: Tensor,
                     antialiased: bool = True) -> tuple[Tensor, Tensor, Projected]:
    """Render with gsplat. Same inputs as our pipeline (activated scales, opacities in 0-1,
    wxyz quaternions, OpenCV camera), same outputs: image (H, W, C), alpha (H, W)."""
    try:
        from gsplat import rasterization
    except ImportError as e:
        raise ImportError("backend='gsplat' needs the gsplat package. See 'Optional: gsplat "
                          "backend' in README.md.") from e
    if not means.is_cuda:
        raise RuntimeError("gsplat only runs on a CUDA GPU. Use backend='torch' on CPU.")

    viewmat = cam.viewmat.to(means)[None]          # (1, 4, 4) world -> camera
    K = cam.K.to(means)[None]                      # (1, 3, 3)
    colors, alphas, meta = rasterization(
        means, quats, scales, opacities, features, viewmat, K, cam.width, cam.height,
        near_plane=0.01, eps2d=0.3,                # same values as project_gaussians
        backgrounds=background[None],
        packed=False,
        rasterize_mode="antialiased" if antialiased else "classic",
    )
    radii = meta["radii"][0]
    if radii.dim() == 2:                           # gsplat >= 1.5 gives (x, y) radii
        radii = radii.max(dim=-1).values
    # meta["opacities"] already includes the antialiasing compensation
    opacity_scale = (meta["opacities"][0] / opacities.clamp_min(1e-12)).detach()
    proj = Projected(means2d=meta["means2d"][0], depths=meta["depths"][0], conics=meta["conics"][0],
                     radii=radii, opacity_scale=opacity_scale)
    return colors[0], alphas[0, ..., 0], proj
