"""The scene: a set of 3D Gaussians and their learnable parameters.

Each Gaussian i is a soft blob with
    mean        mu_i     (3)     where it is
    scale       s_i      (3)     how big it is along its own three axes
    rotation    q_i      (4)     orientation, as a unit quaternion (w, x, y, z)
    opacity     o_i      (1)     how opaque its centre is, in [0, 1]
    colour      SH coeffs (16x3) view-dependent colour, see sh.py

Its 3D covariance (the shape of the blob) is built from scale and rotation:

    Sigma = R S S^T R^T        with S = diag(s), R = rotation matrix of q

Building Sigma this way, instead of learning its 6 numbers directly, guarantees it stays a
valid covariance (symmetric positive semi-definite) whatever the optimiser does.

We store *unconstrained* raw parameters and apply an activation when reading them:
    scale   = exp(log_scale)          always positive
    opacity = sigmoid(opacity_logit)  always in (0, 1)
    quat    = q / |q|                 always unit length
This is the same storage the standard .ply format uses.
"""

from __future__ import annotations

import torch
from torch import Tensor, nn

from .sh import num_sh_coeffs, rgb_to_sh


def quat_to_rotmat(q: Tensor) -> Tensor:
    """(N, 4) quaternions (w, x, y, z), not necessarily normalised -> (N, 3, 3)."""
    q = q / q.norm(dim=-1, keepdim=True).clamp_min(1e-12)
    w, x, y, z = q.unbind(-1)
    return torch.stack([
        1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y),
        2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x),
        2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y),
    ], dim=-1).reshape(-1, 3, 3)


def build_covariance(scales: Tensor, quats: Tensor) -> Tensor:
    """Sigma = R S S^T R^T, returns (N, 3, 3)."""
    M = quat_to_rotmat(quats) * scales[:, None, :]  # R @ diag(s): scales the columns of R
    return M @ M.transpose(1, 2)


class Gaussians:
    """Holds the raw parameters as a dict of nn.Parameter.

    A plain dict (not nn.Module) because densification replaces the tensors with longer ones,
    and that is easier to follow when the parameters are just named tensors.
    """

    def __init__(self, params: dict[str, Tensor], sh_degree: int = 3):
        self.params = {k: nn.Parameter(v) for k, v in params.items()}
        self.max_sh_degree = sh_degree

    # ----- construction -------------------------------------------------------------------
    @classmethod
    def from_points(cls, xyz: Tensor, rgb: Tensor, sh_degree: int = 3,
                    init_opacity: float = 0.1, init_scale: Tensor | None = None) -> "Gaussians":
        """Initialise one Gaussian per point (e.g. COLMAP's sparse points).

        xyz: (N, 3), rgb: (N, 3) in [0, 1].
        init_scale: (N,) isotropic size; defaults to the mean distance to the 3 nearest points,
        so neighbouring blobs just touch.
        """
        n, dev = xyz.shape[0], xyz.device   # create every tensor on the same device as xyz
        if init_scale is None:
            init_scale = knn_mean_distance(xyz, k=3)
        k = num_sh_coeffs(sh_degree)
        sh = torch.zeros(n, k, 3, device=dev)
        sh[:, 0] = rgb_to_sh(rgb)
        params = {
            "means": xyz.clone().float(),
            "log_scales": torch.log(init_scale.to(dev).clamp_min(1e-7))[:, None].repeat(1, 3).float(),
            "quats": torch.tensor([1.0, 0.0, 0.0, 0.0], device=dev).repeat(n, 1),
            "opacity_logits": torch.logit(torch.full((n,), init_opacity, device=dev)),
            "sh0": sh[:, :1].contiguous(),
            "shN": sh[:, 1:].contiguous(),
        }
        return cls(params, sh_degree)

    # ----- activated views of the parameters ----------------------------------------------
    def __len__(self) -> int:
        return self.params["means"].shape[0]

    @property
    def means(self) -> Tensor:
        return self.params["means"]

    @property
    def scales(self) -> Tensor:
        return torch.exp(self.params["log_scales"])

    @property
    def quats(self) -> Tensor:
        q = self.params["quats"]
        return q / q.norm(dim=-1, keepdim=True).clamp_min(1e-12)

    @property
    def opacities(self) -> Tensor:
        return torch.sigmoid(self.params["opacity_logits"])

    @property
    def sh(self) -> Tensor:
        """(N, K, 3) all SH coefficients."""
        return torch.cat([self.params["sh0"], self.params["shN"]], dim=1)

    def covariances(self) -> Tensor:
        return build_covariance(self.scales, self.quats)

    def to(self, device) -> "Gaussians":
        g = Gaussians({k: v.detach().to(device) for k, v in self.params.items()}, self.max_sh_degree)
        return g


def knn_mean_distance(xyz: Tensor, k: int = 3, chunk: int = 4096) -> Tensor:
    """Mean distance from each point to its k nearest neighbours (brute force, in chunks)."""
    n = xyz.shape[0]
    if n <= 1:
        return torch.full((n,), 0.01, device=xyz.device)
    k = min(k, n - 1)
    out = torch.empty(n, device=xyz.device)
    for i in range(0, n, chunk):
        d = torch.cdist(xyz[i:i + chunk], xyz)                 # (chunk, N)
        d = d.topk(k + 1, dim=1, largest=False).values[:, 1:]  # drop the zero distance to itself
        out[i:i + chunk] = d.mean(dim=1)
    return out
