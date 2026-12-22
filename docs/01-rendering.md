# Milestone 1: rendering Gaussians

Training needs a renderer it can differentiate. This page builds one from first principles, in the
same order as the code: `gaussians.py` → `render/project.py` → `sh.py` → `render/rasterize.py`.

![Hand-made scene, four views](../assets/milestone1_orbit_strip.png)

## 1. A 3D Gaussian

A Gaussian is a soft blob. Its density at a point $x$ is

$$G(x) = \exp\left(-\tfrac{1}{2}(x-\mu)^\top \Sigma^{-1} (x-\mu)\right)$$

where $\mu$ is its centre and $\Sigma$ its 3×3 covariance, which sets its size and shape.
Gradient descent could easily make a directly learned $\Sigma$ invalid, because a covariance must
be positive semi-definite. So we build it from a scale vector $s$ and a rotation quaternion $q$:

$$\Sigma = R\,S\,S^\top R^\top, \qquad S = \mathrm{diag}(s),\; R = R(q)$$

This is valid for any $s$ and $q$. The stored parameters are unconstrained ($\log s$, raw $q$,
$\mathrm{logit}(\text{opacity})$), and activations map them into range (`gaussians.py`).

## 2. Projecting to the screen (EWA splatting)

The centre projects with the pinhole model: $u = f_x\,x/z + c_x$, $v = f_y\,y/z + c_y$.

The shape is harder because perspective is non-linear. Near the centre we replace the projection by
its first-order Taylor expansion, i.e. its Jacobian $J$. A linear map of a Gaussian is still a Gaussian,
so the 2D covariance on screen is

$$\Sigma' = J\,W\,\Sigma\,W^\top J^\top,\qquad
J = \begin{pmatrix} f_x/z & 0 & -f_x x/z^2 \\ 0 & f_y/z & -f_y y/z^2 \end{pmatrix}$$

with $W$ the world→camera rotation. This is the EWA splatting approximation (Zwicker et al., 2001).

We add 0.3 px² to the diagonal so that no splat is thinner than a pixel. With anti-aliasing on, we
also scale opacity by $\sqrt{\det\Sigma'_{\text{before}}/\det\Sigma'_{\text{after}}}$. This is the 2D Mip
filter from Mip-Splatting, and it stops tiny distant Gaussians from turning into bright dots when you
zoom out.

## 3. Colour that depends on view direction

Each Gaussian stores spherical harmonic coefficients instead of a single RGB value. For the
unit direction $d$ from the camera to the Gaussian, its colour is $\sum_k c_k Y_k(d) + 0.5$. At degree 0
this is a constant colour. Degree 3 uses 16 coefficients per channel, enough for soft highlights
and reflections. In the demo, the red ring turns magenta as the camera orbits because it has one
degree-1 coefficient.

## 4. Blending: front-to-back alpha compositing

For a pixel $p$, sort the Gaussians that cover it by depth. Each one contributes

$$\alpha_i = o_i \exp\left(-\tfrac{1}{2} d_i^\top \Sigma_i'^{-1} d_i\right),\quad d_i = p - \mu'_i$$

$$C(p) = \sum_i c_i\,\alpha_i\,T_i,\qquad T_i = \prod_{j<i} (1 - \alpha_j)$$

$T_i$ is the transmittance, the fraction of light that still gets through everything in front.
NeRF uses the same equation with samples along a ray. Here the samples are whole Gaussians,
which is why splatting is so much faster.

## 5. Making it fast enough: tiles

Testing every Gaussian against every pixel would cost millions × millions. The rasterizer does
what the official CUDA code does:

1. Split the image into 16×16-pixel tiles.
2. List every tile that each Gaussian's 3σ circle touches, as (tile, Gaussian) pairs.
3. Sort the Gaussians by depth once, then *stable*-sort the pairs by tile. Each tile now holds a
   depth-sorted list.
4. Blend each tile's 256 pixels against only its own list.

Our version batches many tiles into padded tensors of shape (tiles, Gaussians per tile, 256) and
lets PyTorch do the arithmetic. Autograd then supplies every gradient needed for training.
`tests/test_render.py` checks the output against a literal per-pixel loop, to within 1e-4.

## Try it

```bash
python examples/01_render_handmade_scene.py
```

Then edit `make_scene()` in the script. You can flatten a blob, rotate the arm, lower an opacity,
or raise the ring's SH coefficient. The script also writes `scene.ply`, which you can open
at [superspl.at/editor](https://superspl.at/editor).
