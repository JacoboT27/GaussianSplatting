"""--segment and the viewer: class names, filtering, and what is sent to the browser."""

import numpy as np
import pytest
import torch

from main import parse_args
from splat.camera import Camera
from splat.gaussians import Gaussians
from splat.semantics.segment import find_classes
from splat.semantics.vote import keep_classes
from splat.viewer import splat_arrays, start_camera

NAMES = {39: "bottle", 60: "dining table", 84: "cardboard"}


def gaussians(n=4, size=0.2):
    return Gaussians.from_points(torch.rand(n, 3), torch.rand(n, 3), init_opacity=0.9,
                                 init_scale=torch.full((n,), size))


def test_segment_flag_takes_any_number_of_classes():
    assert parse_args(["v.mp4"]).segment is None
    assert parse_args(["v.mp4", "--segment", "bottle"]).segment == ["bottle"]
    args = parse_args(["v.mp4", "--segment", "bottle,cardboard", "dining table", "--object-detection"])
    assert args.segment == ["bottle", "cardboard", "dining table"] and args.object_detection


def test_class_names_are_found_whatever_the_case_and_typos_get_a_hint():
    assert find_classes(["Bottle", "dining table", "bottle"], NAMES) == [39, 60]
    with pytest.raises(ValueError, match="Did you mean bottle"):
        find_classes(["bottles"], NAMES)


def test_keep_classes_leaves_the_kept_gaussians_unchanged():
    g = gaussians()
    kept = keep_classes(g, torch.tensor([39, -1, 84, 60]), [39, 84])
    assert len(kept) == 2
    for k in g.params:
        torch.testing.assert_close(kept.params[k], g.params[k][[0, 2]])


def test_tiny_and_huge_gaussians_survive_16_bit_covariances():
    for size in (1e-3, 1e4):
        cov = splat_arrays(gaussians(size=size), scale=10.0)["covariances"].astype(np.float16)
        assert np.isfinite(cov).all() and (np.diagonal(cov, axis1=1, axis2=2) > 0).all()


def test_viewer_starts_at_the_first_photo():
    cam = Camera.look_at((0, 0, -4), (0.5, 0.5, 0.5))
    start = start_camera(gaussians(200), [cam])
    torch.testing.assert_close(start["position"], cam.center)
    assert (start["target"] - 0.5).norm() < 0.5
    assert start["up"][1] < -0.9                            # y points down in COLMAP scenes


def test_filtering_away_everything_still_gives_a_valid_scene():
    assert len(keep_classes(gaussians(), torch.full((4,), -1), [39])) == 0
