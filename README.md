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

> **Status:** milestones 0 to 5 are done: data and capture checks, the renderer, training on
> real photos and MCMC densification. Bonsai trains to 26.5 dB held-out PSNR in 14 minutes on an
> RTX 5070. See [results](#results) and the [roadmap](#roadmap).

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
  render/gsplat_backend.py optional: the same render with gsplat's CUDA kernels
  io/colmap.py             reads COLMAP's binary model (written from the spec)
  io/frames.py             video -> sharp frames
  io/sfm.py                photos -> camera poses with COLMAP (pycolmap), then undistort
  io/ply.py                standard 3DGS .ply read/write
  capture/check.py         capture quality report
  semantics/segment.py     objects in one photo with Mask2Former (133 COCO-panoptic classes)
  semantics/vote.py        photo labels -> one class per Gaussian, by blending weight
  viewer.py                scenes in browser windows you can rotate (viser)
  train/densify_mcmc.py    MCMC densification: relocate, grow, position noise
scripts/check_gpu.py       check that PyTorch can use the GPU, and what to fix if not
scripts/patch_gsplat_windows.py  two edits so gsplat's CUDA code compiles on Windows
scripts/mcmc_ablation.py   compare MCMC settings in one command, prints a table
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
pytest                         # 26 tests, a few seconds (4 more need gsplat and a GPU)
```

If `check_gpu.py` reports a CPU-only build, reinstall the GPU build inside your environment:
`pip install --force-reinstall torch --index-url https://download.pytorch.org/whl/cu132`

### Optional: gsplat backend (faster training)

[gsplat](https://github.com/nerfstudio-project/gsplat) runs the same maths as our renderer as
fused CUDA kernels. It is optional: `--backend torch` (ours) stays the default and is what the
code is about; `--backend gsplat` only makes training faster.

There are **no prebuilt gsplat wheels for an RTX 50-series GPU** (the newest are for PyTorch 2.4
and CUDA 12.4, which cannot target Blackwell). `pip install gsplat` installs the Python part
only, and gsplat compiles its CUDA code itself the first time it is used, which takes several
minutes. That needs a CUDA toolkit whose major version matches your PyTorch (13.x for the cu132
build: check with `python -c "import torch; print(torch.version.cuda)"`):

**Ubuntu (easier):** install the CUDA toolkit (`nvcc`) of the same major version, then
```bash
pip install gsplat ninja jaxtyping rich
TORCH_CUDA_ARCH_LIST=12.0 python -m pytest tests/test_gsplat_backend.py   # first run compiles
```

**Windows:** install the CUDA toolkit of the same major version and Visual Studio 2022 Build
Tools ("Desktop development with C++"). Open the *x64 Native Tools Command Prompt for VS 2022*,
activate your venv there, then
```bat
pip install gsplat ninja jaxtyping rich
python scripts/patch_gsplat_windows.py
set TORCH_CUDA_ARCH_LIST=12.0
python -m pytest tests/test_gsplat_backend.py
```
`patch_gsplat_windows.py` makes two small edits to the installed gsplat 1.5.x so that it compiles
with MSVC (a GCC-only compiler flag, and a Windows header that `#define`s `small`). It is safe
to run twice; run it again after reinstalling or upgrading gsplat. Run the first gsplat import from that prompt, because the compiler (`cl.exe`) must be on the
path. After that the compiled kernels are cached and any terminal works.

Confirmed working: Windows with an RTX 5070, Python 3.12, PyTorch cu128 build, CUDA Toolkit
12.8 and VS 2022 Build Tools, with the patch script above; all 3 tests in
`tests/test_gsplat_backend.py` pass, including the GPU image and gradient comparison. The CUDA
code also compiles for `sm_120` with CUDA 13.2 and PyTorch 2.16 on Linux (no GPU run there yet). If the build fails with `Unsupported .version` from `ptxas`, the parts
of your CUDA toolkit are from different releases: reinstall one toolkit version.

Then train with `python main.py my_video.mp4 --backend gsplat`. The test compares images and
gradients of both backends on the same scene, so if it passes, both train the same model.

## Quick start

```bash
# 1. Render a hand-made scene (milestone 1): writes outputs/milestone1/orbit.gif and scene.ply
python examples/01_render_handmade_scene.py

# 2. Get a real scene with camera poses already computed
python scripts/download_data.py --scene bonsai --resolution images_8   # --list shows all scenes

# 3. Train it with MCMC densification (milestone 5)
python examples/05_train_mcmc.py data/bonsai --images images_8 --steps 2000

# Your own video or photos: frames, capture check, camera poses with COLMAP, training
python main.py my_video.mp4            # writes outputs/my_video/scene.ply
python main.py my_photos/
```

`main.py` picks the image size and number of steps from your data, and shows training progress
as it goes. Before training it checks the camera poses. It stops if COLMAP could not place
some of the photos, or if the camera path *jumps*: two neighbouring frames ended up far apart,
which usually means part of the scene was placed in the wrong spot. Then look at
`pose_check/camera_map.png` (a top-down view of the cameras: they should trace one smooth path
around the object) and re-film slower, or pass `--train-anyway`. `--poses-only` stops after the
poses, and a second run reuses them instead of running COLMAP again.

Every run ends by opening the scene in a browser window that you can rotate and zoom
(`--no-view` skips it). Two flags work with the objects in the scene:

```bash
# Also label every Gaussian with one of 133 COCO classes, and show the labelled scene
python main.py my_video.mp4 --object-detection

# Keep only the classes you name, as many as you like; writes only_bottle_cardboard.ply
python main.py my_video.mp4 --segment bottle cardboard
```

Trained scenes and labels are reused when you run the same input again, so trying another
`--segment` takes seconds. `python -m splat.viewer scene.ply` shows any scene again.

Read the [capture guide](docs/capture.md) before you film your own scene.

## Results

Mip-NeRF 360 **bonsai** at 1/8 resolution (390×260), with 255 training photos and 37 held-out
photos (every 8th), 2,000 steps on an RTX 5070. The first three rows use our pure-PyTorch
renderer; the last uses gsplat's CUDA kernels. PSNR and SSIM are measured on the held-out photos.

| Run | Gaussians | PSNR dB | SSIM | Time | Peak GPU memory |
| --- | --- | --- | --- | --- | --- |
| Milestone 4: no densification (`04_train_real_scene.py --steps 2000`) | 150,000 | 26.32 | 0.877 | 15.9 min | 2.7 GB |
| Milestone 5: MCMC, relocation at a fixed 150k (`05_train_mcmc.py --steps 2000`) | 150,000 | 26.54 | 0.872 | 13.8 min | 2.7 GB |
| Milestone 5: MCMC, growing 5% per 100 steps (`--steps 2000 --cap 300000`) | 256,546 | 27.01 | 0.884 | 16.9 min | 2.7 GB |
| Milestone 6b: same as the row above, with `--backend gsplat` | 256,546 | 26.94 | 0.883 | 0.4 min | 2.7 GB |

At the same Gaussian count, MCMC is a tie with no densification in this short run: +0.2 dB
PSNR and −0.005 SSIM. The third row has more Gaussians than the other two, so it is not a
like-for-like comparison: letting MCMC grow from 150k toward a 300k cap (256,546 by the time
growth stops at step 1,600) adds about 0.5 dB for 3 more minutes. The paper's larger gains come
with more Gaussians and 30,000 steps.

The gsplat row trains the same model about 40 times faster (the log prints time in tenths of a
minute, so 0.4 min means roughly 20-30 s). Its quality is within 0.07 dB and 0.001 SSIM of our
renderer, which fits a single run of a training that uses random noise and random photo order,
since `tests/test_gsplat_backend.py` shows the two renderers give the same images and gradients.
The memory column matches too, but it may be the training's own tensors (photos, Adam state)
rather than either renderer. At 0.01 s per step, the paper's 30,000 steps should take minutes instead of
hours.

What we learned getting MCMC stable (1,000-step comparisons on the same scene, from
`scripts/mcmc_ablation.py`):

- **The first version went NaN** around step 1,450 and scored 23.67 dB. We never reproduced
  the NaN itself. The likely cause is the position noise, which grows with the square of a
  Gaussian's size: it explains why some large, nearly transparent Gaussians ended up as far as
  ±20,000 units out, in a scene 5 units across. We then changed several things at once: the
  noise step is capped at the Gaussian's own size, there are two guards against infinite
  gradients, and the starting opacity and count changed. The NaN has not come back since.
  Separately, a synthetic test showed the paper's relocation formula overflowing in float32 at
  30 or more copies. That was not seen in a training run, but `densify_mcmc.py` now uses an
  equivalent integral that stays finite.
- **Starting choices mattered more than the regulariser.** Compared at step 1,000:

| Start | PSNR dB at step 1,000 |
| --- | --- |
| No densification (reference) | 25.20 |
| MCMC, 100k points, opacity 0.5 (paper-style) | 23.23 |
| MCMC, 100k points, opacity 0.1 | 24.74 |
| MCMC, 100k points, opacity 0.1, no regularisers | 24.71 |
| MCMC, 150k points, opacity 0.1 (now the default) | 25.30 |

## Roadmap

| # | Milestone | What you learn | Status |
| --- | --- | --- | --- |
| 0 | Data: dataset download, capture guide, capture check, video frames | What makes a good capture; camera poses | Done |
| 1 | Render a hand-made scene (`examples/01_…`) | Covariance, EWA projection, SH colour, tile rasterization, alpha blending | Done |
| 2 | Fit a single image with Gaussians (`examples/02_…`) | Gradient descent through a renderer | Done |
| 3 | Recover a synthetic 3D scene from known cameras (`examples/03_…`) | Multi-view optimisation; why one view is not enough | Done |
| 4 | Train on real photos (`examples/04_…`: COLMAP poses, L1 + SSIM, SH warm-up) | The full 3DGS training loop | Done |
| 5 | MCMC densification (`examples/05_…`) | Relocating Gaussians instead of hand-tuned clone/split rules | Done |
| 6a | Own video or photos to camera poses (`main.py`: frames, COLMAP via pycolmap, undistort, pose check) | Structure from motion; how to tell good poses from bad | Done |
| 6b | gsplat CUDA backend (`--backend gsplat`) | Speed: same maths, fused kernels | Done |
| 7 | Labelled splats: Mask2Former COCO-panoptic labels voted onto Gaussians, then instances | Lifting 2D segmentation into 3D | Classes done (`--object-detection`, `--segment`); separating objects of one class is on hold |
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
