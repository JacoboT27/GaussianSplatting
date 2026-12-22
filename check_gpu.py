"""Check that PyTorch can use your NVIDIA GPU, and say what to fix if it can't.

    python scripts/check_gpu.py
"""

import sys

import torch

INSTALL = "pip install --force-reinstall torch --index-url https://download.pytorch.org/whl/cu132"

print(f"PyTorch {torch.__version__}, built for CUDA {torch.version.cuda or '-- (CPU-only build)'}")

if torch.version.cuda is None:
    print("\nThis is the CPU-only build of PyTorch, so the GPU can't be used.")
    print("Reinstall the GPU build inside your environment with:\n")
    print(f"    {INSTALL}\n")
    sys.exit(1)

if not torch.cuda.is_available():
    print("\nPyTorch has CUDA support but can't see a GPU. Usually the NVIDIA driver is missing or")
    print("too old for this CUDA version: update it (CUDA 13 needs driver 580 or newer), reboot,")
    print("and check that `nvidia-smi` works.")
    sys.exit(1)

name = torch.cuda.get_device_name(0)
major, minor = torch.cuda.get_device_capability(0)
total = torch.cuda.get_device_properties(0).total_memory / 2**30
print(f"GPU: {name}, compute capability {major}.{minor}, {total:.1f} GB")

if f"sm_{major}{minor}" not in torch.cuda.get_arch_list():
    print(f"\nThis PyTorch build has no kernels for sm_{major}{minor} (it has {torch.cuda.get_arch_list()}).")
    print(f"RTX 50-series cards need a CUDA 12.8+ build:\n\n    {INSTALL}\n")
    sys.exit(1)

# A tiny render on the GPU, end to end.
from splat.camera import Camera
from splat.gaussians import Gaussians
from splat.render import render

g = Gaussians.from_points(torch.randn(500, 3) * 0.3, torch.rand(500, 3), sh_degree=0,
                          init_scale=torch.full((500,), 0.05)).to("cuda")
cam = Camera.look_at([0, 0, -3], [0, 0, 0], width=128, height=128).to("cuda")
img = render(g, cam).image
torch.cuda.synchronize()
print(f"Test render on the GPU: OK ({tuple(img.shape)}, device {img.device})")
print("\nAll good: training will run on the GPU.")
