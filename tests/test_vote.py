"""Votes = blending weights, checked on small scenes where the answer is known."""

import importlib.util

import pytest
import torch

from splat.camera import Camera
from splat.gaussians import Gaussians
from splat.render import render
from splat.semantics.vote import UNLABELLED, count_votes, pick_labels, render_labels

CAM = Camera.look_at((0, 0, -4), (0, 0, 0), width=48, height=32)


def scene(xyz, opacity, size=0.25):
    xyz = torch.tensor(xyz, dtype=torch.float32)
    g = Gaussians.from_points(xyz, torch.ones(len(xyz), 3), init_opacity=opacity,
                              init_scale=torch.full((len(xyz),), size))
    for p in g.params.values():
        p.requires_grad_(False)
    return g


def test_votes_are_the_blending_weights():
    torch.manual_seed(0)
    g = scene((torch.rand(12, 3) * 2 - 1).tolist(), 0.6)
    class_map = torch.randint(0, 3, (32, 48))
    class_map[class_map == 2] = UNLABELLED
    votes = torch.zeros(12, 134)
    count_votes(g, CAM, class_map, votes)
    for i in range(12):                                    # weights of Gaussian i, the slow way
        only_i = torch.zeros(12, 1)
        only_i[i] = 1.0
        w = render(g, CAM, features=only_i).image[..., 0]
        for c in (0, 1, UNLABELLED):
            assert torch.isclose(votes[i, c], w[class_map == c].sum(), rtol=1e-3, atol=1e-4)
    assert votes[:, 2:UNLABELLED].abs().sum() == 0


def test_hidden_gaussian_gets_almost_no_votes():
    g = scene([[0, 0, 0], [0, 0, 1], [0, 0, 2], [0, 0, 3]], 0.99, size=0.5)       # in a row, away from us
    votes = torch.zeros(4, 134)
    count_votes(g, CAM, torch.zeros(32, 48, dtype=torch.long), votes)
    assert (votes[:, 0].diff() < 0).all() and votes[3, 0] < 0.05 * votes[0, 0]


def test_left_and_right_get_their_own_class():
    g = scene([[-1, 0, 0], [1, 0, 0], [0, 0, -50]], 0.9)                          # the last is behind us
    class_map = torch.full((32, 48), 5)
    class_map[:, 24:] = 7
    votes = torch.zeros(3, 134)
    count_votes(g, CAM, class_map, votes)
    label, share = pick_labels(votes)
    left, right = (5, 7) if votes[0, 5] > votes[0, 7] else (7, 5)
    assert label.tolist() == [left, right, -1] and left != right
    assert share[:2].min() > 0.95
    seen = render_labels(g, label, CAM)
    known = seen != UNLABELLED
    assert known.any() and (seen == class_map)[known].float().mean() > 0.95


@pytest.mark.skipif(importlib.util.find_spec("gsplat") is None or not torch.cuda.is_available(),
                    reason="needs gsplat and a CUDA GPU")
def test_both_renderers_count_the_same_votes():
    torch.manual_seed(0)
    g = scene((torch.rand(12, 3) * 2 - 1).tolist(), 0.6).to("cuda")
    for p in g.params.values():
        p.requires_grad_(False)
    class_map = torch.randint(0, 6, (32, 48), device="cuda")
    votes = {b: torch.zeros(12, 134, device="cuda") for b in ("torch", "gsplat")}
    for backend, v in votes.items():
        count_votes(g, CAM.to("cuda"), class_map, v, backend)
    difference = (votes["torch"] - votes["gsplat"]).abs().sum() / votes["torch"].sum()
    assert difference < 0.02                       # gsplat draws the faint rims slightly further out
