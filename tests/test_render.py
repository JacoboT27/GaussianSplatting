"""Renderer tests.

The key test compares the tile rasterizer against a brute-force reference that loops over
pixels and Gaussians in the most literal way possible. If the tiling, sorting or padding logic
were wrong, the two would disagree.
"""

import math

import numpy as np
import pytest
import torch

from splat.camera import Camera
from splat.gaussians import Gaussians, build_covariance, quat_to_rotmat
from splat.io.ply import load_ply, save_ply
from splat.render import render
from splat.render.project import project_gaussians
from splat.render.rasterize import ALPHA_MAX, ALPHA_MIN, rasterize
from splat.sh import C0, eval_sh


def random_scene(n=60, seed=0, sh_degree=1):
    g = torch.Generator().manual_seed(seed)
    k = (sh_degree + 1) ** 2
    params = {
        "means": (torch.rand(n, 3, generator=g) - 0.5) * 2.0,
        "log_scales": torch.log(torch.rand(n, 3, generator=g) * 0.15 + 0.02),
        "quats": torch.randn(n, 4, generator=g),
        "opacity_logits": torch.randn(n, generator=g),
        "sh0": torch.randn(n, 1, 3, generator=g),
        "shN": 0.3 * torch.randn(n, k - 1, 3, generator=g),
    }
    return Gaussians(params, sh_degree)


def brute_force(means2d, conics, colors, opac, depths, radii, W, H, bg):
    img = np.zeros((H, W, colors.shape[1]))
    order = np.argsort(depths)
    for py in range(H):
        for px in range(W):
            T, c = 1.0, np.zeros(colors.shape[1])
            for i in order:
                if radii[i] <= 0:
                    continue
                # only Gaussians whose 3-sigma box touches this pixel's tile are considered,
                # mirror that here with the same tile test
                ts = 16
                tx, ty = px // ts, py // ts
                if not (math.floor((means2d[i, 0] - radii[i]) / ts) <= tx <= math.floor((means2d[i, 0] + radii[i]) / ts)
                        and math.floor((means2d[i, 1] - radii[i]) / ts) <= ty <= math.floor((means2d[i, 1] + radii[i]) / ts)):
                    continue
                dx, dy = px + 0.5 - means2d[i, 0], py + 0.5 - means2d[i, 1]
                a, b, cc = conics[i]
                power = -0.5 * (a * dx * dx + cc * dy * dy) - b * dx * dy
                if power > 0:
                    continue
                alpha = min(ALPHA_MAX, opac[i] * math.exp(power))
                if alpha < ALPHA_MIN:
                    continue
                c += colors[i] * alpha * T
                T *= 1 - alpha
            img[py, px] = c + T * bg
    return img


def test_tile_rasterizer_matches_brute_force():
    torch.manual_seed(0)
    gs = random_scene()
    cam = Camera.look_at([0, 0, -3.5], [0, 0, 0], width=40, height=29, fov_deg=50)
    p = project_gaussians(gs.means, gs.covariances(), cam)
    colors = torch.rand(len(gs), 3)
    opac = gs.opacities * p.opacity_scale
    bg = torch.tensor([0.2, 0.3, 0.4])
    img, _ = rasterize(p.means2d, p.conics, colors, opac, p.depths, p.radii, cam.width, cam.height, bg,
                       max_elements=5000)  # tiny budget forces many batches
    ref = brute_force(*(x.detach().numpy() for x in (p.means2d, p.conics, colors, opac, p.depths, p.radii)),
                      cam.width, cam.height, bg.numpy())
    assert np.abs(img.detach().numpy() - ref).max() < 1e-4


def test_single_gaussian_centre_pixel():
    """An opaque-ish round Gaussian centred on a pixel: centre = o*c + (1-o)*bg."""
    params = {
        "means": torch.tensor([[0.0, 0.0, 0.0]]),
        "log_scales": torch.log(torch.full((1, 3), 0.2)),
        "quats": torch.tensor([[1.0, 0, 0, 0]]),
        "opacity_logits": torch.logit(torch.tensor([0.8])),
        "sh0": torch.zeros(1, 1, 3),
        "shN": torch.zeros(1, 0, 3),
    }
    gs = Gaussians(params, 0)
    cam = Camera.look_at([0, 0, -2], [0, 0, 0], width=33, height=33)
    cam.cx = cam.cy = 16.5  # centre of pixel (16, 16)
    bg = torch.tensor([1.0, 0.0, 0.0])
    out = render(gs, cam, background=bg, antialiased=False)
    centre = out.image[16, 16]
    expected = 0.8 * 0.5 + 0.2 * bg   # SH zero -> colour 0.5 grey
    assert torch.allclose(centre, expected, atol=1e-5)


def test_front_gaussian_occludes_back():
    params = {
        "means": torch.tensor([[0.0, 0.0, 1.0], [0.0, 0.0, 0.0]]),   # first one is farther
        "log_scales": torch.log(torch.full((2, 3), 0.3)),
        "quats": torch.tensor([[1.0, 0, 0, 0]] * 2),
        "opacity_logits": torch.logit(torch.tensor([0.95, 0.95])),
        "sh0": torch.zeros(2, 1, 3),
        "shN": torch.zeros(2, 0, 3),
    }
    gs = Gaussians(params, 0)
    cam = Camera.look_at([0, 0, -2], [0, 0, 0], width=32, height=32)
    feats = torch.tensor([[1.0, 0, 0], [0, 0, 1.0]])   # far = red, near = blue
    img = render(gs, cam, features=feats).image
    c = img[16, 16]
    assert c[2] > 0.9 and c[0] < 0.1


def test_gradients_flow_to_every_parameter():
    gs = random_scene(n=30)
    cam = Camera.look_at([0.3, -0.2, -3], [0, 0, 0], width=48, height=32)
    out = render(gs, cam)
    out.image.mean().backward()
    for name, p in gs.params.items():
        assert p.grad is not None, name
        assert torch.isfinite(p.grad).all(), name
        assert p.grad.abs().sum() > 0, name


def test_projection_of_centre():
    cam = Camera.look_at([0, 0, -2], [0, 0, 0], width=100, height=80)
    means = torch.tensor([[0.0, 0.0, 0.0], [0.5, 0.0, 0.0]])
    covs = build_covariance(torch.full((2, 3), 0.1), torch.tensor([[1.0, 0, 0, 0]] * 2))
    p = project_gaussians(means, covs, cam)
    assert torch.allclose(p.means2d[0], torch.tensor([50.0, 40.0]))
    # +x in the world is to the right in this camera (up = -y), at depth 2
    assert torch.isclose(p.means2d[1, 0], torch.tensor(50.0 + cam.fx * 0.5 / 2))


def test_rotation_matrix_is_orthonormal():
    R = quat_to_rotmat(torch.randn(10, 4))
    eye = torch.eye(3).expand(10, 3, 3)
    assert torch.allclose(R @ R.transpose(1, 2), eye, atol=1e-5)
    assert torch.allclose(torch.linalg.det(R), torch.ones(10), atol=1e-5)


def test_sh_degree0_is_constant_colour():
    coeffs = torch.randn(5, 16, 3)
    dirs = torch.nn.functional.normalize(torch.randn(5, 3), dim=-1)
    rgb = eval_sh(0, coeffs, dirs)
    assert torch.allclose(rgb, torch.clamp_min(C0 * coeffs[:, 0] + 0.5, 0))


def test_ply_roundtrip(tmp_path):
    gs = random_scene(n=7, sh_degree=3)
    feats = np.random.rand(7, 4).astype(np.float32)
    save_ply(gs, tmp_path / "s.ply", extra={"feat": feats})
    gs2, extra = load_ply(tmp_path / "s.ply")
    for k in gs.params:
        assert torch.allclose(gs.params[k], gs2.params[k]), k
    assert np.allclose(extra["feat"], feats)
