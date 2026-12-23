"""Densification as Markov Chain Monte Carlo (Kheradmand et al., "3D Gaussian Splatting as
Markov Chain Monte Carlo", NeurIPS 2024).

The problem: training only moves the Gaussians it starts with. Where COLMAP found few points
(thin branches, plain walls) there are too few Gaussians to show detail, and Gaussians whose
opacity drops to ~0 are wasted.

The original 3DGS fixes this with hand-tuned rules ("clone a Gaussian if its gradient is
large", "split it if it is also big", "delete it if transparent"). The MCMC view is simpler:

  * Think of the Gaussians as *samples* from a distribution that puts more samples where the
    image needs them. Training (gradient steps + a little noise) is then a sampler: Stochastic
    Gradient Langevin Dynamics. `add_noise` is that noise. It mostly moves nearly transparent
    Gaussians, so they explore the scene instead of sitting where they are useless.
  * Densification becomes *moving samples*, not creating them out of nothing:
      - `relocate`: every "dead" Gaussian (opacity < 0.005) is teleported onto a live one,
        picked with probability proportional to opacity.
      - `add`: every 100 steps the count grows by 5% the same way, until a hard cap. You choose
        the cap, so you choose the memory and speed.
  * When N Gaussians end up stacked where 1 was, the rendered image must not change, or the
    move would undo training. `relocation_opacity_scale` picks the new opacity and scale so
    that N stacked copies look like the original (the paper's Eq. 9).
  * Two small regularisers on opacity and scale keep Gaussians from staying large and
    half-transparent, so dead ones keep appearing to be recycled.

Read in this order: relocation_opacity_scale -> relocate -> add -> add_noise.
"""

from __future__ import annotations

import math

import torch
from torch import Tensor, nn

from ..gaussians import Gaussians, build_covariance

def relocation_opacity_scale(opacity: Tensor, scale: Tensor, copies: Tensor) -> tuple[Tensor, Tensor]:
    """New opacity and scale for each of `copies` Gaussians that replace one Gaussian.

    Opacity: N copies blended on top of each other let through (1 - o')^N of the light, so
    to match the original's (1 - o):   o' = 1 - (1 - o)^(1/N).

    Scale: chosen so that the N stacked copies block the same *total* amount of light as the
    original. Along a line through the centre, a Gaussian of size s blocks o * exp(-x^2/2s^2);
    N stacked copies of size s' block 1 - (1 - o' exp(-x^2/2s'^2))^N. Integrating both over x
    and solving for s' gives

        s' = s * o / D,    D = 2/sqrt(pi) * integral_0^inf  1 - (1 - o' exp(-u^2))^N  du

    The paper (Kheradmand et al., Eq. 9) writes D as a double sum of binomial terms with
    alternating signs, which is the same number but loses all precision in float32 once N
    reaches about 30 (it came out inf or negative). The integrand here is between 0 and 1 and
    smooth, so a simple trapezoid rule on u in [0, 8] is accurate and always positive.
    For N = 1 it gives D = o, so the Gaussian is unchanged.
    """
    n = copies.to(torch.float64)[:, None]
    o = opacity.to(torch.float64)
    new_o = 1.0 - torch.pow(1.0 - o, 1.0 / n[:, 0])
    u = torch.linspace(0.0, 8.0, 513, dtype=torch.float64, device=opacity.device)
    covered = 1.0 - torch.pow(1.0 - new_o[:, None] * torch.exp(-u * u), n)
    denom = 2.0 / math.sqrt(math.pi) * torch.trapezoid(covered, u, dim=1)
    new_scale = (o / denom.clamp_min(1e-12)).to(scale.dtype)[:, None] * scale
    return new_o.to(opacity.dtype), new_scale


class MCMCDensifier:
    def __init__(self, cap_max: int, refine_start: int = 500, refine_stop: int = 25_000,
                 refine_every: int = 100, growth: float = 1.05, min_opacity: float = 0.005,
                 noise_lr: float = 5e5, opacity_reg: float = 0.01, scale_reg: float = 0.01):
        self.cap_max, self.growth, self.min_opacity = cap_max, growth, min_opacity
        self.refine_start, self.refine_stop, self.refine_every = refine_start, refine_stop, refine_every
        self.noise_lr, self.opacity_reg, self.scale_reg = noise_lr, opacity_reg, scale_reg

    # ---- called from the training loop ---------------------------------------------------------
    def regularization(self, g: Gaussians) -> Tensor:
        """Added to the loss: pushes unneeded Gaussians towards transparent and small."""
        return self.opacity_reg * g.opacities.mean() + self.scale_reg * g.scales.mean()

    def step(self, step: int, g: Gaussians, optimizer: torch.optim.Optimizer, lr_means: float) -> dict:
        """Call after optimizer.step(). Returns counts for logging."""
        info = {}
        if (self.refine_start <= step < self.refine_stop and step % self.refine_every == 0):
            info["relocated"] = self.relocate(g, optimizer)
            info["added"] = self.add(g, optimizer)
        self.add_noise(g, lr_means)
        return info

    # ---- the three moves -------------------------------------------------------------------------
    @torch.no_grad()
    def relocate(self, g: Gaussians, optimizer) -> int:
        """Move every dead Gaussian onto a live one, chosen in proportion to opacity."""
        opacity = g.opacities
        dead = torch.where(opacity <= self.min_opacity)[0]
        alive = torch.where(opacity > self.min_opacity)[0]
        if len(dead) == 0 or len(alive) == 0:
            return 0
        sources = self._sample_sources(g, alive, len(dead))
        self._split_opacity_and_scale(g, sources)
        for p in g.params.values():
            p[dead] = p[sources]                                 # copy every parameter
        _reset_adam_rows(optimizer, g, torch.cat([sources, dead]))
        return len(dead)

    @torch.no_grad()
    def add(self, g: Gaussians, optimizer) -> int:
        """Grow the count by `growth` (5%), up to the cap, by copying live Gaussians."""
        n = len(g)
        n_new = min(self.cap_max, int(self.growth * n)) - n
        if n_new <= 0:
            return 0
        alive = torch.arange(n, device=g.means.device)
        sources = self._sample_sources(g, alive, n_new)
        self._split_opacity_and_scale(g, sources)
        _append_rows(optimizer, g, sources)
        return n_new

    @torch.no_grad()
    def add_noise(self, g: Gaussians, lr_means: float) -> None:
        """Langevin noise on positions, shaped like each Gaussian and nearly zero unless it is
        almost transparent: sigmoid(100 * ((1 - opacity) - 0.995)) is ~1 only for opacity < 0.005.

        The step grows with the square of the Gaussian's size (covariance x noise). The paper's
        setting starts Gaussians small, but a large, nearly transparent one can be thrown hundreds
        of scene-widths in one step: that is how a run of ours ended with blobs at +-20,000 units
        and NaNs. So we cap each step at the Gaussian's own largest radius. Small Gaussians, the
        usual case, are not affected.
        """
        gate = torch.sigmoid(100.0 * ((1.0 - g.opacities) - 0.995))
        noise = torch.randn_like(g.means) * gate[:, None] * self.noise_lr * lr_means
        scales = g.scales
        step = (build_covariance(scales, g.quats) @ noise[:, :, None])[:, :, 0]
        max_step = scales.max(dim=1).values
        shrink = (max_step / step.norm(dim=1).clamp_min(1e-12)).clamp(max=1.0)
        g.params["means"].add_(step * shrink[:, None])

    # ---- helpers -----------------------------------------------------------------------------------
    @staticmethod
    def _sample_sources(g: Gaussians, candidates: Tensor, n: int) -> Tensor:
        probs = g.opacities[candidates]
        return candidates[torch.multinomial(probs, n, replacement=True)]

    @staticmethod
    def _split_opacity_and_scale(g: Gaussians, sources: Tensor) -> None:
        """A source picked k times becomes k+1 Gaussians: itself and k copies."""
        copies = torch.bincount(sources, minlength=len(g))[sources] + 1
        new_o, new_s = relocation_opacity_scale(g.opacities[sources], g.scales[sources], copies)
        new_o = new_o.clamp(1e-3, 1.0 - torch.finfo(new_o.dtype).eps)
        g.params["opacity_logits"][sources] = torch.logit(new_o)
        g.params["log_scales"][sources] = torch.log(new_s.clamp_min(1e-12))


# ---- optimizer bookkeeping ------------------------------------------------------------------------
# Adam keeps running averages (exp_avg, exp_avg_sq) per parameter entry. A Gaussian that was just
# moved must not inherit the momentum of its old position, and new Gaussians need fresh rows.

def _group_of(optimizer, param):
    for group in optimizer.param_groups:
        if group["params"][0] is param:
            return group
    raise KeyError("parameter not in optimizer")


def _reset_adam_rows(optimizer, g: Gaussians, rows: Tensor) -> None:
    for p in g.params.values():
        state = optimizer.state.get(p, {})
        for key in ("exp_avg", "exp_avg_sq"):
            if key in state:
                state[key][rows] = 0


def _append_rows(optimizer, g: Gaussians, sources: Tensor) -> None:
    """Append copies of rows `sources` to every parameter, with zeroed Adam state."""
    for name, old in list(g.params.items()):
        new = nn.Parameter(torch.cat([old.detach(), old.detach()[sources]]))
        group = _group_of(optimizer, old)
        group["params"][0] = new
        state = optimizer.state.pop(old, {})
        for key in ("exp_avg", "exp_avg_sq"):
            if key in state:
                v = state[key]
                state[key] = torch.cat([v, torch.zeros((len(sources), *v.shape[1:]), device=v.device, dtype=v.dtype)])
        if state:
            optimizer.state[new] = state
        g.params[name] = new
