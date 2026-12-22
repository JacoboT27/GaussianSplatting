# Gaussian Splatting from Scratch

A readable PyTorch implementation of 3D Gaussian Splatting. You give it photos or a video and get
back a 3D scene that renders in real time. Every part of the method is written by hand so the
ideas stay visible: the projection maths, the tile rasterizer, the training loop and the
densification. The recipe follows current practice (MCMC densification, anti-aliased
rendering) rather than the 2023 original.

```bash
python main.py path/to/photos_or_video.mp4
```

![A hand-made scene rendered by the from-scratch rasterizer from four viewpoints](assets/milestone1_orbit_strip.png)

> **Status:** milestones 0 and 1 are done: data, capture checks and the full renderer.
> Training (milestone 4) is next. See the [roadmap](#roadmap).

## What the output is

The output is neither a mesh nor a plain point cloud. It is a `.ply` file holding hundreds of
thousands to millions of small, soft, semi-transparent 3D Gaussians. Each one stores 59 numbers:

| Property | Numbers | Meaning |
| --- | --- | --- |
| Position | 3 | Centre of the blob |
| Scale | 3 | Size along its three axes |
| Rotation | 4 | Orientation, as a quaternion |
| Opacity | 1 | How see-through it is |
| Colour | 48 | Spherical harmonics, so colour changes with viewing angle |

To render the scene, project every blob onto the screen, sort them front to back and blend them.
Because the blobs have size, orientation, transparency and view-dependent colour, the result looks
photographic. A point cloud looks like dust, and a mesh struggles with hair, foliage and
reflections. The file opens in free viewers such as [SuperSplat](https://superspl.at/editor), and
in Unity, Unreal and Blender through plugins.

## How it works

```
photos / video ─► sharp frames ─► COLMAP ─► initial Gaussians ─► training loop ─► scene.ply
                                (camera poses,                 render → compare with
                                 sparse points)                photo → gradient step →
                                                               grow / prune (MCMC)
```

1. **Camera poses.** COLMAP (structure-from-motion) works out where each photo was taken, and
   produces a sparse cloud of matched 3D points.
2. **Initialise.** We place one Gaussian on each sparse point.
3. **Train.** We render the Gaussians from a photo's viewpoint and compare the result with the real
   photo (L1 + SSIM). Because the renderer is differentiable, every pixel's error tells every
   Gaussian how to move, resize, rotate and recolour. We repeat for about 30,000 steps.
4. **Grow and prune.** Gaussians that fade away are moved to where detail is missing (MCMC
   densification, Kheradmand et al., 2024).

Concept notes, one per milestone, are in [`docs/`](docs).

## Repository layout

```
main.py                    CLI: input path -> scene
splat/
  camera.py                pinhole camera, world->camera transforms
  gaussians.py             parameters, activations, covariance = R S S^T R^T
  sh.py                    spherical harmonics (view-dependent colour)
  render/project.py        3D Gaussian -> 2D ellipse (EWA splatting)
  render/rasterize.py      tile binning, depth sort, alpha blending, in pure PyTorch
  io/colmap.py             reads COLMAP's binary model (written from the spec)
  io/frames.py             video -> sharp frames
  io/ply.py                standard 3DGS .ply read/write
  capture/check.py         capture quality report
scripts/check_gpu.py       check that PyTorch can use the GPU, and what to fix if not
scripts/download_data.py   fetch one Mip-NeRF 360 scene (about 100-300 MB, not the 12.5 GB archive)
examples/                  runnable demo per milestone
docs/                      concept notes and the capture guide
tests/                     renderer vs brute force, gradients, projection, .ply round trip
```

## Setup

Tested with Python 3.12. An NVIDIA GPU is needed to train real scenes; milestones 0 to 3 also run
on a CPU. RTX 50-series (Blackwell) cards need a PyTorch build for **CUDA 12.8 or newer**. Current
PyTorch uses CUDA 13.2, which needs NVIDIA driver 580 or newer.

> **Install PyTorch from PyTorch's own index, not from PyPI.** On Windows, PyPI only has the
> CPU build, so a plain `pip install torch` silently gives you a PyTorch that can't see the GPU.
> Every option below takes care of this. Afterwards, run `python scripts/check_gpu.py`.

### Option A: conda (recommended on Ubuntu)

```bash
conda env create -f environment.yml
conda activate splat
pip install -e . --no-deps
python scripts/check_gpu.py
```

### Option B: venv + pip (Linux or Windows)

```bash
python -m venv .venv
source .venv/bin/activate              # Windows PowerShell: .venv\Scripts\Activate.ps1
pip install torch --index-url https://download.pytorch.org/whl/cu132    # GPU build, first
pip install -r requirements.txt
pip install -e . --no-deps
python scripts/check_gpu.py
```

Without an NVIDIA GPU, use `pip install torch` for the first install line instead. For video input
you also need `ffmpeg` on your PATH: `sudo apt install ffmpeg` on Ubuntu, `winget install ffmpeg`
on Windows.

### Option C: Docker (Linux, or Windows with WSL2)

Requires the [NVIDIA Container Toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/install-guide.html).

```bash
docker build -t splat .
docker run --gpus all --rm splat python scripts/check_gpu.py
docker run --gpus all --rm -v "$PWD/data:/workspace/data" -v "$PWD/outputs:/workspace/outputs" \
    splat python main.py data/garden --images images_4
```

### Check the install

```bash
python scripts/check_gpu.py    # should end with "All good: training will run on the GPU."
pytest                         # 8 tests, a few seconds
```

If `check_gpu.py` reports a CPU-only build, reinstall the GPU build inside your environment:
`pip install --force-reinstall torch --index-url https://download.pytorch.org/whl/cu132`

## Quick start

```bash
# 1. Render a hand-made scene (milestone 1): writes outputs/milestone1/orbit.gif and scene.ply
python examples/01_render_handmade_scene.py

# 2. Get a real scene with camera poses already computed
python scripts/download_data.py --scene garden            # --list shows all scenes

# 3. Run the pipeline (capture check now, training from milestone 4)
python main.py data/garden --images images_4

# Your own video or photos
python main.py my_video.mp4
python main.py my_photos/
```

Read the [capture guide](docs/capture.md) before you film your own scene.

## Roadmap

| # | Milestone | What you learn | Status |
| --- | --- | --- | --- |
| 0 | Data: dataset download, capture guide, capture check, video frames | What makes a good capture; camera poses | Done |
| 1 | Render a hand-made scene | Covariance, EWA projection, SH colour, tile rasterization, alpha blending | Done |
| 2 | Fit a single image with 2D Gaussians | Gradient descent through a renderer | Next |
| 3 | Recover a synthetic 3D scene from 50 views | Multi-view optimisation without COLMAP noise | Planned |
| 4 | Train on real photos (COLMAP, L1 + SSIM, SH warm-up) | The full 3DGS training loop | Planned |
| 5 | MCMC densification and anti-aliasing | Modern densification; quality vs Gaussian budget | Planned |
| 6 | Video input end to end, gsplat CUDA backend | Speed: same maths, fused kernels | Planned |
| 7 | Semantic splats: per-Gaussian CLIP/SAM features, text queries | Lifting 2D foundation models into 3D | Planned |
| 8 | Feed-forward comparison (AnySplat) | Pose-free, training-free reconstruction | Planned |

## References

- Kerbl, Kopanas, Leimkühler, Drettakis. [3D Gaussian Splatting for Real-Time Radiance Field Rendering](https://arxiv.org/abs/2308.04079). SIGGRAPH 2023.
- Zwicker, Pfister, van Baar, Gross. EWA Splatting. IEEE TVCG 2002.
- Kheradmand et al. [3D Gaussian Splatting as Markov Chain Monte Carlo](https://arxiv.org/abs/2404.09591). NeurIPS 2024.
- Yu et al. [Mip-Splatting: Alias-free 3D Gaussian Splatting](https://arxiv.org/abs/2311.16493). CVPR 2024.
- Ye et al. [gsplat: An Open-Source Library for Gaussian Splatting](https://arxiv.org/abs/2409.06765). 2024.
- Barron et al. [Mip-NeRF 360](https://jonbarron.info/mipnerf360/). CVPR 2022 (dataset).
- Schönberger, Frahm. [Structure-from-Motion Revisited](https://colmap.github.io/) (COLMAP). CVPR 2016.
- Jiang et al. [AnySplat: Feed-forward 3D Gaussian Splatting from Unconstrained Views](https://arxiv.org/abs/2505.23716). 2025.

## License

MIT
