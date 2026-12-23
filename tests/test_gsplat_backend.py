"""Our renderer vs gsplat.

Two levels, so that as much as possible is checked without a GPU:

1. Projection (CPU, needs only `pip install gsplat`): gsplat ships a plain-PyTorch reference
   of its projection kernel. Our project_gaussians must give the same 2D centres, depths,
   conics and antialiasing compensation. This pins down the conventions the two share:
   world->camera matrix, intrinsics, quaternion order, the 0.3 px blur.
2. Full render and gradients (GPU + gsplat): the image, the alpha, and the gradient of a loss
   with respect to every parameter must match between backend="torch" and backend="gsplat".
"""

import importlib.util
import pytest
import torch

from splat.camera import Camera
from splat.render import render
from splat.render.project import project_gaussians

from test_render import random_scene

HAS_GSPLAT = importlib.util.find_spec("gsplat") is not None
needs_gsplat = pytest.mark.skipif(not HAS_GSPLAT, reason="gsplat is not installed")
needs_gpu = pytest.mark.skipif(not (HAS_GSPLAT and torch.cuda.is_available()),
                               reason="needs gsplat and a CUDA GPU")


def camera(W=96, H=64):
    return Camera.look_at(torch.tensor([0.3, -0.4, -3.0]), torch.zeros(3), width=W, height=H,
                          fov_deg=60.0)


@needs_gsplat
def test_projection_matches_gsplat_reference():
    from gsplat.cuda._torch_impl import _fully_fused_projection

    g = random_scene(n=200, seed=1)
    cam = camera()
    covs = g.covariances()
    ours = project_gaussians(g.means, covs, cam, antialiased=True)
    radii, means2d, depths, conics, comp = _fully_fused_projection(
        g.means, covs, cam.viewmat[None], cam.K[None], cam.width, cam.height,
        eps2d=0.3, near_plane=0.01, calc_compensations=True)

    visible = (ours.radii > 0) & (radii[0].max(dim=-1).values > 0)
    assert visible.sum() > 50
    for name, a, b in [("means2d", ours.means2d, means2d[0]), ("depths", ours.depths, depths[0]),
                       ("conics", ours.conics, conics[0]), ("compensation", ours.opacity_scale, comp[0])]:
        torch.testing.assert_close(a[visible], b[visible], rtol=1e-4, atol=1e-5, msg=name)


@needs_gpu
@pytest.mark.parametrize("antialiased", [True, False])
def test_render_and_gradients_match(antialiased):
    torch.manual_seed(0)
    results = {}
    for backend in ("torch", "gsplat"):
        g = random_scene(n=300, seed=2, sh_degree=3).to("cuda")
        for p in g.params.values():
            p.requires_grad_(True)
        cam = camera().to("cuda")
        target = torch.rand(cam.height, cam.width, 3, generator=torch.Generator().manual_seed(3)).cuda()
        out = render(g, cam, backend=backend, antialiased=antialiased,
                     background=torch.tensor([0.2, 0.3, 0.4], device="cuda"))
        loss = (out.image - target).abs().mean()
        loss.backward()
        results[backend] = (out.image.detach(), out.alpha.detach(),
                            {k: p.grad.clone() for k, p in g.params.items()})

    img_t, alpha_t, grads_t = results["torch"]
    img_g, alpha_g, grads_g = results["gsplat"]
    # gsplat draws splats out to 3.33 sigma where ours stops at 3 sigma, so a few faint pixels
    # differ slightly; on average the images must be practically identical
    assert (img_t - img_g).abs().mean() < 1e-3
    assert (img_t - img_g).abs().max() < 2e-2
    assert (alpha_t - alpha_g).abs().mean() < 1e-3
    for name in grads_t:
        a, b = grads_t[name].flatten(), grads_g[name].flatten()
        cos = torch.dot(a, b) / (a.norm() * b.norm() + 1e-20)
        rel = (a - b).norm() / (a.norm() + 1e-20)
        assert cos > 0.99 and rel < 0.1, f"{name}: cosine {cos:.4f}, relative error {rel:.4f}"
