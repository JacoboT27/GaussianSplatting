"""Look at scenes in 3D: one browser window per scene, that you can rotate and zoom.

The drawing is done by viser (pip install viser), a small web server that runs on your own
computer. It sends the Gaussians to the browser, and the browser splats them on the GPU, so it
works the same on Windows and Linux and needs neither CUDA nor gsplat. The server only accepts
connections from this computer.

Two differences with our own renderer: the browser uses each Gaussian's base colour only, so
reflections do not change as you move, and it has no antialiasing. For full quality open the
.ply in SuperSplat.

main.py opens these windows when a run ends. To look at any scene again:
    python -m splat.viewer outputs/my_video/scene.ply --scene outputs/my_video/posed
"""

from __future__ import annotations

import argparse
import html
import math
import webbrowser
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import torch

from .camera import Camera
from .gaussians import Gaussians
from .sh import sh_to_rgb

VIEW_DISTANCE = 50.0


@dataclass
class View:
    """One window. With `tint` (N, 3) the Gaussians are coloured by label, and the window gets a
    slider that fades between the real colours and the label colours."""
    title: str
    gaussians: Gaussians
    tint: np.ndarray | None = None
    legend: list[tuple[str, np.ndarray]] = field(default_factory=list)       # (name, RGB in 0-1)


def viewer_available() -> bool:
    try:
        import viser  # noqa: F401
    except ImportError:
        return False
    return True


@torch.no_grad()
def start_camera(gaussians: Gaussians, cams: list[Camera] | None) -> dict:
    """Start where the first photo was taken, turning around what that photo looks at."""
    means = gaussians.means.cpu()
    if not cams:
        centre = means.median(0).values
        distance = 2 * (means - centre).norm(dim=1).median().item()
        return {"position": centre + torch.tensor([0.0, 0.0, -distance]), "target": centre,
                "up": torch.tensor([0.0, -1.0, 0.0]), "fov": 1.0}
    cam = cams[0].to("cpu")
    p = means @ cam.R.T + cam.t
    # Distance to the target: the typical depth of the solid Gaussians in the middle of the photo.
    middle = (p[:, 2] > 0.01) & (gaussians.opacities.cpu() > 0.5) & \
        (p[:, 0].abs() < 0.2 * p[:, 2]) & (p[:, 1].abs() < 0.2 * p[:, 2])
    distance = p[middle, 2].median() if middle.any() else p[:, 2].abs().median()
    # Image y points down, so "up" is minus the camera's y axis, averaged over all photos.
    up = -torch.stack([c.R[1].cpu() for c in cams]).mean(0)
    return {"position": cam.center, "target": cam.center + distance * cam.R[2],
            "up": up / up.norm(), "fov": 2 * math.atan(cam.height / (2 * cam.fy))}


@torch.no_grad()
def splat_arrays(gaussians: Gaussians, scale: float) -> dict[str, np.ndarray]:
    """What the browser needs, with the whole scene enlarged by `scale`.

    viser sends covariances as 16-bit floats, which cannot tell very small numbers apart.
    Enlarging the scene moves them into the range where they can."""
    cov = gaussians.covariances().cpu() * scale**2
    largest = cov.diagonal(dim1=1, dim2=2).amax(1).clamp_min(1e-12)
    cov = cov * (6e4 / largest).clamp_max(1.0)[:, None, None]                 # 16 bits end at 65504
    return {"centers": (gaussians.means.cpu() * scale).numpy(),
            "covariances": cov.numpy(),
            "rgbs": sh_to_rgb(gaussians.params["sh0"][:, 0].cpu()).clamp(0, 1).numpy(),
            "opacities": gaussians.opacities.cpu()[:, None].numpy()}


def open_view(view: View, start: dict, port: int = 8080):
    """Start the server for one window. Returns it; server.get_port() says where it listens."""
    import viser
    server = viser.ViserServer(host="127.0.0.1", port=port, label=view.title, verbose=False)
    server.gui.configure_theme(show_logo=False, show_share_button=False, dark_mode=True)
    server.scene.set_background_image(np.zeros((2, 2, 3), np.uint8))          # black, as in training

    scale = VIEW_DISTANCE / max(float((start["target"] - start["position"]).norm()), 1e-6)
    server.scene.set_up_direction(start["up"].numpy())
    camera = server.initial_camera
    camera.position = (start["position"] * scale).numpy()
    camera.look_at = (start["target"] * scale).numpy()
    camera.fov = start["fov"]
    camera.far = 200 * VIEW_DISTANCE

    arrays = splat_arrays(view.gaussians, scale)
    real = arrays["rgbs"]
    server.gui.add_markdown(f"**{view.title}**  \n{len(view.gaussians):,} Gaussians")
    if view.tint is None:
        server.scene.add_gaussian_splats("/scene", **arrays)
        return server

    mix = lambda a: (1 - a) * real + a * view.tint
    arrays["rgbs"] = mix(0.6)
    splats = server.scene.add_gaussian_splats("/scene", **arrays)
    strength = server.gui.add_slider("Label colour", min=0.0, max=1.0, step=0.2, initial_value=0.6,
                                     hint="0 = real colours, 1 = label colours only")
    strength.on_update(lambda _: setattr(splats, "rgbs", mix(strength.value)))
    rows = "".join(
        f'<div style="font-size:13px"><span style="display:inline-block;width:12px;height:12px;'
        f'margin-right:8px;background:rgb({r:.0f},{g:.0f},{b:.0f})"></span>{html.escape(name)}</div>'
        for name, (r, g, b) in ((name, 255 * colour) for name, colour in view.legend))
    server.gui.add_html(f'<div style="padding:0 1em 1em;max-height:50vh;overflow-y:auto">{rows}</div>')
    return server


def show(views: list[View], cams: list[Camera] | None = None) -> None:
    """Open every view in its own browser window and wait until the user presses Enter."""
    start = start_camera(views[0].gaussians, cams)            # the same start, so they are easy to compare
    servers, port = [], 8080
    for view in views:
        server = open_view(view, start, port)
        port = server.get_port() + 1
        url = f"http://127.0.0.1:{server.get_port()}"
        print(f"  {view.title}: {url}", flush=True)
        servers.append(server)
        webbrowser.open_new(url)
    try:
        input("Drag to rotate, scroll to zoom, right-drag to move. Press Enter here to close the viewer. ")
    except (EOFError, KeyboardInterrupt):
        pass
    for server in servers:
        server.stop()


def main():
    from .io.colmap import find_sparse_dir, read_model
    from .io.ply import load_ply
    ap = argparse.ArgumentParser(description="Look at one or more .ply scenes in the browser.")
    ap.add_argument("ply", nargs="+")
    ap.add_argument("--scene", default=None, help="folder with the COLMAP poses, to start at the first photo")
    args = ap.parse_args()
    cams = read_model(find_sparse_dir(args.scene)).to_cameras() if args.scene else None
    show([View(Path(p).name, load_ply(p)[0]) for p in args.ply], cams)


if __name__ == "__main__":
    main()
