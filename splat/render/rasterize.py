"""Step 2 of rendering: blend the projected 2D Gaussians into an image, in pure PyTorch.

For one pixel, take the Gaussians that cover it sorted front to back (by depth). Gaussian i
contributes

    alpha_i = opacity_i * exp(-0.5 * d_i^T  Sigma_i^-1  d_i)      (d_i = pixel - centre_i)

and the pixel colour is ordinary front-to-back alpha compositing:

    C = sum_i  c_i * alpha_i * T_i       with  T_i = prod_{j<i} (1 - alpha_j)

T_i is the "transmittance": how much light still gets through everything in front of i.
Whatever is left at the end, T_final, shows the background.

Doing this for every pixel against every Gaussian would be far too slow, so we use the same
tile-based scheme as the official CUDA rasterizer:

  1. Split the image into 16x16-pixel tiles.
  2. For each Gaussian, list every tile its 3-sigma circle touches. A Gaussian touching 4 tiles
     becomes 4 (tile, gaussian) pairs.
  3. Sort the pairs by tile, and within a tile by depth. Sorting all Gaussians by depth once and
     then doing a *stable* sort by tile id gives exactly that.
  4. Every tile now has its own short, depth-sorted list. Blend each tile's 256 pixels against
     only that list.

The CUDA version runs one thread per pixel. Here we batch many tiles together as padded tensors
of shape (tiles, max_gaussians_per_tile, 256 pixels) and let PyTorch do the maths. Autograd
then gives us the gradients for free, which is all training needs.
"""

from __future__ import annotations

import torch
from torch import Tensor

ALPHA_MIN = 1.0 / 255.0   # contributions smaller than this are skipped (as in the original)
ALPHA_MAX = 0.99          # never fully opaque, keeps gradients alive behind a Gaussian


def rasterize(means2d: Tensor, conics: Tensor, colors: Tensor, opacities: Tensor,
              depths: Tensor, radii: Tensor, width: int, height: int,
              background: Tensor | None = None, tile_size: int = 16,
              max_elements: int = 2**25) -> tuple[Tensor, Tensor]:
    """Alpha-blend N projected Gaussians.

    means2d (N, 2), conics (N, 3), colors (N, C) with any number of channels C,
    opacities (N,), depths (N,), radii (N,) where 0 means "skip".
    max_elements bounds memory: tiles are processed in batches of about this many
    (tile x gaussian x pixel) entries.

    Returns image (H, W, C) and alpha (H, W), where alpha = 1 - T_final.
    """
    device, C = means2d.device, colors.shape[1]
    tiles_x = (width + tile_size - 1) // tile_size
    tiles_y = (height + tile_size - 1) // tile_size
    n_tiles = tiles_x * tiles_y
    P = tile_size * tile_size

    # ---- 1-2. which tiles does each Gaussian touch? (integer bookkeeping, no gradients) ----
    with torch.no_grad():
        r = radii
        u, v = means2d[:, 0].detach(), means2d[:, 1].detach()
        tx0 = torch.clamp(torch.floor((u - r) / tile_size), 0, tiles_x).long()
        tx1 = torch.clamp(torch.floor((u + r) / tile_size) + 1, 0, tiles_x).long()
        ty0 = torch.clamp(torch.floor((v - r) / tile_size), 0, tiles_y).long()
        ty1 = torch.clamp(torch.floor((v + r) / tile_size) + 1, 0, tiles_y).long()
        w_t, h_t = tx1 - tx0, ty1 - ty0
        counts = torch.where(r > 0, w_t * h_t, torch.zeros_like(w_t))

        # ---- 3. sort by depth, expand into (tile, gaussian) pairs, stable-sort by tile ------
        order = torch.argsort(depths.detach())
        order = order[counts[order] > 0]
        cnt = counts[order]
        gauss_ids = torch.repeat_interleave(order, cnt)
        start = torch.repeat_interleave(torch.cumsum(cnt, 0) - cnt, cnt)
        k = torch.arange(gauss_ids.shape[0], device=device) - start  # index inside the rectangle
        tile_xs = tx0[gauss_ids] + k % w_t[gauss_ids]
        tile_ys = ty0[gauss_ids] + k // w_t[gauss_ids]
        tile_ids = tile_ys * tiles_x + tile_xs
        tile_ids, perm = torch.sort(tile_ids, stable=True)
        gauss_ids = gauss_ids[perm]

        per_tile = torch.bincount(tile_ids, minlength=n_tiles)
        tile_start = torch.cumsum(per_tile, 0) - per_tile
        rank = torch.arange(gauss_ids.shape[0], device=device) - tile_start[tile_ids]

        # Pixel centres of every tile: (n_tiles, P, 2)
        py, px = torch.meshgrid(torch.arange(tile_size, device=device),
                                torch.arange(tile_size, device=device), indexing="ij")
        local = torch.stack([px.flatten(), py.flatten()], -1).float() + 0.5
        tyy, txx = torch.meshgrid(torch.arange(tiles_y, device=device),
                                  torch.arange(tiles_x, device=device), indexing="ij")
        origins = torch.stack([txx.flatten(), tyy.flatten()], -1).float() * tile_size
        pixels = origins[:, None, :] + local[None, :, :]

    # ---- 4. blend, a batch of consecutive tiles at a time ---------------------------------
    per_tile_cpu = per_tile.tolist()
    out_color, out_T = [], []
    t0 = 0
    while t0 < n_tiles:
        # grow the batch while (tiles * longest list * pixels) stays under the budget
        t1, kmax = t0, 0
        while t1 < n_tiles:
            k_new = max(kmax, per_tile_cpu[t1])
            if t1 > t0 and (t1 - t0 + 1) * max(k_new, 1) * P > max_elements:
                break
            kmax, t1 = k_new, t1 + 1
        color, T = _blend_tiles(t0, t1, kmax, tile_ids, gauss_ids, rank, pixels,
                                means2d, conics, colors, opacities)
        out_color.append(color)
        out_T.append(T)
        t0 = t1

    color = torch.cat(out_color)  # (n_tiles, P, C)
    T = torch.cat(out_T)          # (n_tiles, P)
    if background is not None:
        color = color + T[..., None] * background.to(color)

    # tiles -> image, then crop the padding of the last tile row/column
    def untile(x: Tensor) -> Tensor:
        x = x.reshape(tiles_y, tiles_x, tile_size, tile_size, -1)
        x = x.permute(0, 2, 1, 3, 4).reshape(tiles_y * tile_size, tiles_x * tile_size, -1)
        return x[:height, :width]

    return untile(color), 1.0 - untile(T[..., None])[..., 0]


def _blend_tiles(t0, t1, kmax, tile_ids, gauss_ids, rank, pixels, means2d, conics, colors,
                 opacities):
    n, C = t1 - t0, colors.shape[1]
    P = pixels.shape[1]
    if kmax == 0:
        return colors.new_zeros(n, P, C), colors.new_ones(n, P)

    # Padded (n, kmax) table of Gaussian ids for these tiles, -1 = empty slot.
    sel = (tile_ids >= t0) & (tile_ids < t1)
    table = torch.full((n, kmax), -1, dtype=torch.long, device=colors.device)
    table[tile_ids[sel] - t0, rank[sel]] = gauss_ids[sel]
    pad = table < 0
    idx = table.clamp_min(0)

    mu = means2d[idx]                    # (n, k, 2)
    con = conics[idx]                    # (n, k, 3)
    d = pixels[t0:t1, None, :, :] - mu[:, :, None, :]            # (n, k, P, 2)
    dx, dy = d[..., 0], d[..., 1]
    power = -0.5 * (con[..., 0:1] * dx * dx + con[..., 2:3] * dy * dy) - con[..., 1:2] * dx * dy

    alpha = torch.clamp_max(opacities[idx][..., None] * torch.exp(power), ALPHA_MAX)
    skip = pad[..., None] | (power > 0) | (alpha < ALPHA_MIN)
    alpha = torch.where(skip, torch.zeros_like(alpha), alpha)    # (n, k, P)

    # Exclusive cumulative product: T_i = prod_{j<i} (1 - alpha_j)
    one_minus = 1.0 - alpha
    T_incl = torch.cumprod(one_minus, dim=1)
    T_excl = torch.cat([torch.ones_like(T_incl[:, :1]), T_incl[:, :-1]], dim=1)
    weights = alpha * T_excl                                     # (n, k, P)

    color = torch.einsum("nkp,nkc->npc", weights, colors[idx])
    return color, T_incl[:, -1]
