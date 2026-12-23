"""Save and load Gaussians in the standard 3DGS .ply layout.

This is the de-facto exchange format: SuperSplat, the antimatter15 web viewer, the Unity and
Unreal plugins and most other tools read exactly these property names.

A .ply file is a short text header that names the columns, followed by one binary row of
float32 values per Gaussian. Columns, in order:

    x y z                 position
    nx ny nz              normals (unused, always 0, kept for compatibility)
    f_dc_0..2             SH degree-0 coefficients (the base colour)
    f_rest_0..44          higher SH coefficients, stored channel by channel (all R, then G, then B)
    opacity               *logit* of the opacity
    scale_0..2            *log* of the scales
    rot_0..3              quaternion w, x, y, z (not necessarily normalised)
    <extra columns>       optional, e.g. semantic features; viewers ignore unknown columns

Writing the format ourselves takes ~40 lines with numpy, so there is no dependency for it.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from ..gaussians import Gaussians
from ..sh import num_sh_coeffs


def _columns(n_rest: int, extra: dict[str, np.ndarray]) -> list[str]:
    cols = ["x", "y", "z", "nx", "ny", "nz", "f_dc_0", "f_dc_1", "f_dc_2"]
    cols += [f"f_rest_{i}" for i in range(n_rest)]
    cols += ["opacity", "scale_0", "scale_1", "scale_2", "rot_0", "rot_1", "rot_2", "rot_3"]
    for name, arr in extra.items():
        cols += [name] if arr.ndim == 1 else [f"{name}_{i}" for i in range(arr.shape[1])]
    return cols


def save_ply(gaussians: Gaussians, path: str | Path,
             extra: dict[str, np.ndarray] | None = None) -> None:
    extra = extra or {}
    p = {k: v.detach().float().cpu().numpy() for k, v in gaussians.params.items()}
    n = p["means"].shape[0]
    rest = p["shN"].transpose(0, 2, 1).reshape(n, -1)  # (N, K-1, 3) -> (N, 3*(K-1)), channel-major
    blocks = [p["means"], np.zeros((n, 3), np.float32), p["sh0"].reshape(n, 3), rest,
              p["opacity_logits"][:, None], p["log_scales"], p["quats"]]
    blocks += [a.reshape(n, -1).astype(np.float32) for a in extra.values()]
    data = np.concatenate(blocks, axis=1).astype("<f4")

    cols = _columns(rest.shape[1], extra)
    assert len(cols) == data.shape[1]
    header = ["ply", "format binary_little_endian 1.0", f"element vertex {n}"]
    header += [f"property float {c}" for c in cols] + ["end_header"]

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "wb") as f:
        f.write(("\n".join(header) + "\n").encode("ascii"))
        f.write(data.tobytes())


def load_ply(path: str | Path) -> tuple[Gaussians, dict[str, np.ndarray]]:
    """Returns the Gaussians and any extra columns, grouped by name prefix."""
    with open(path, "rb") as f:
        cols, n = [], 0
        assert f.readline().strip() == b"ply"
        while True:
            line = f.readline().decode("ascii").strip()
            if line.startswith("format") and "binary_little_endian" not in line:
                raise ValueError("Only binary little-endian .ply files are supported")
            if line.startswith("element vertex"):
                n = int(line.split()[-1])
            elif line.startswith("property"):
                if line.split()[1] != "float":
                    raise ValueError(f"Unsupported property type: {line}")
                cols.append(line.split()[-1])
            elif line == "end_header":
                break
        data = np.frombuffer(f.read(n * len(cols) * 4), dtype="<f4").reshape(n, len(cols))

    col = {c: i for i, c in enumerate(cols)}
    get = lambda names: torch.from_numpy(data[:, [col[c] for c in names]].copy())
    n_rest = sum(c.startswith("f_rest_") for c in cols)
    k = 1 + n_rest // 3
    degree = int(round(k ** 0.5)) - 1
    assert num_sh_coeffs(degree) == k, "f_rest count does not match an SH degree"

    params = {
        "means": get(["x", "y", "z"]),
        "log_scales": get(["scale_0", "scale_1", "scale_2"]),
        "quats": get(["rot_0", "rot_1", "rot_2", "rot_3"]),
        "opacity_logits": get(["opacity"])[:, 0],
        "sh0": get(["f_dc_0", "f_dc_1", "f_dc_2"])[:, None, :],
        "shN": get([f"f_rest_{i}" for i in range(n_rest)]).reshape(n, 3, k - 1).transpose(1, 2).contiguous(),
    }

    known = set(_columns(n_rest, {}))
    extra: dict[str, list[int]] = {}
    for c in cols:
        if c not in known:
            base = c.rsplit("_", 1)[0] if c.rsplit("_", 1)[-1].isdigit() else c
            extra.setdefault(base, []).append(col[c])
    extras = {name: data[:, idx[0]].copy() if len(idx) == 1 else data[:, idx].copy()
              for name, idx in extra.items()}
    return Gaussians(params, degree), extras
