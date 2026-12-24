"""Step 2 of labelling the scene: carry the photo labels over to the 3D Gaussians, by voting.

Step 1 gives a class to every pixel of a photo. We want a class for every Gaussian. They are
linked by the renderer, which already decides how much each Gaussian contributes to each pixel:

    pixel p  =  sum_i  w_ip * colour_i          w_ip = alpha_i * T_i   (see render/rasterize.py)

So let every pixel vote for its own class, on every Gaussian, with strength w_ip:

    votes[i, c]  =  sum of w_ip over all pixels p of class c, in all photos

A Gaussian in front of the camera gets strong votes. One hidden behind a wall has w = 0, so it
gets none from that photo, without us having to think about occlusion. In the end each
Gaussian takes the class with the most votes. One photo can be wrong; most of them rarely are.

The trick: we never write the weights down (pixels x Gaussians is far too many numbers). Give
each Gaussian a made-up feature f[i, c] and render it like a colour:

    image[p, c]  =  sum_i  w_ip * f[i, c]

Add up image[p, c] over the pixels p of class c, and take the gradient of that sum with respect
to f[i, c]. What multiplies f[i, c] is exactly the sum of w_ip above: the gradient IS the votes.
The same call that trained the scene now counts votes, with either renderer. Nothing is being
trained here: there is one backward pass per photo and no optimizer.

Run (on Windows with --backend gsplat: from the x64 Native Tools window, as for training):
    python -m splat.semantics.vote outputs/my_scene/scene.ply outputs/my_video/posed --backend gsplat

Writes to outputs/labels (or --out):
    classes.ply          the scene painted with one flat colour per class: open it in SuperSplat
    scene_labels.ply     the original scene plus two columns, `label` (0-132, -1 = none) and
                         `label_share` (the winner's share of the votes, 0-1)
    check_<photo>.png    photo | what the model saw in it | the 3D labels rendered from there
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch import Tensor

from ..camera import Camera
from ..gaussians import Gaussians
from ..io.colmap import find_sparse_dir, read_model
from ..io.ply import load_ply, save_ply
from ..render import render
from ..sh import rgb_to_sh
from .segment import MODEL, NUM_THINGS, Segment, clean_name, draw_segments, load_model, \
    segment_colour, segment_photo

NUM_CLASSES = 133
UNLABELLED = NUM_CLASSES      # pixels without a label vote too, in an extra last column


def classes_of_photo(photo: Image.Image, processor, model, threshold: float) -> np.ndarray:
    """(height, width) class per pixel. The segment numbers are dropped: "chair 2" in one photo
    may be "chair 5" in the next. Telling the chairs apart is the next step."""
    seg_map, segments = segment_photo(photo, processor, model, threshold)
    class_of_segment = np.full(len(segments) + 1, UNLABELLED)
    for s in segments:
        class_of_segment[s.id] = s.class_id
    return class_of_segment[seg_map]


def count_votes(gaussians: Gaussians, cam: Camera, class_map: Tensor, votes: Tensor,
                backend: str = "torch") -> None:
    """Add one photo's votes to `votes`, (N, 134). class_map: (H, W) with classes 0-133."""
    # Only the classes in this photo get a channel, usually 10-20 of them instead of 134.
    present, channel = class_map.unique(return_inverse=True)
    f = torch.zeros(len(gaussians), len(present), device=votes.device, requires_grad=True)
    image = render(gaussians, cam, features=f, backend=backend).image             # (H, W, present)
    # From every pixel pick the channel of its own class, and add them up.
    image.gather(2, channel[..., None]).sum().backward()
    votes[:, present] += f.grad


def pick_labels(votes: Tensor, min_votes: float = 0.1) -> tuple[Tensor, Tensor]:
    """Most votes wins. Returns the class per Gaussian (-1 = none) and the winner's share.

    A Gaussian stays unlabelled if "unlabelled" wins, or if the photos hardly ever saw it: one
    vote is one pixel fully covered by this Gaussian, in one photo."""
    total = votes.sum(1)
    best, label = votes.max(1)
    label = torch.where((label == UNLABELLED) | (total < min_votes), -1, label)
    return label, best / total.clamp_min(1e-12)


@torch.no_grad()
def render_labels(gaussians: Gaussians, label: Tensor, cam: Camera, backend: str = "torch") -> Tensor:
    """(H, W) class per pixel seen from `cam`: blend the labels like colours, strongest wins."""
    present, channel = torch.where(label < 0, UNLABELLED, label).unique(return_inverse=True)
    one_hot = torch.nn.functional.one_hot(channel, len(present)).float()
    out = render(gaussians, cam, features=one_hot, backend=backend)
    classes = present[out.image.argmax(2)]
    return torch.where(out.alpha > 0.5, classes, UNLABELLED)


def class_colours(label: Tensor, classes: list[int]) -> Tensor:
    """(N, 3) flat colour per Gaussian. Colours go by position in `classes`; unlabelled is grey."""
    rgb = torch.full((len(label), 3), 0.25)
    for i, c in enumerate(classes):
        rgb[label.cpu() == c] = torch.from_numpy(segment_colour(i)).float()
    return rgb


def keep_classes(gaussians: Gaussians, label: Tensor, wanted: list[int]) -> Gaussians:
    """Only the Gaussians whose class is in `wanted`, otherwise unchanged."""
    keep = torch.isin(label, torch.tensor(wanted, device=label.device))
    params = {k: v.detach()[keep.to(v.device)] for k, v in gaussians.params.items()}
    return Gaussians(params, gaussians.max_sh_degree)


def paint_by_class(gaussians: Gaussians, label: Tensor, classes: list[int]) -> Gaussians:
    """A copy of the scene where every Gaussian has the flat colour of its class."""
    rgb = class_colours(label, classes)
    params = {k: v.detach().clone() for k, v in gaussians.params.items()}
    params["sh0"] = rgb_to_sh(rgb)[:, None, :].to(params["sh0"])
    params["shN"] = torch.zeros_like(params["shN"])             # no view-dependent colour
    return Gaussians(params, gaussians.max_sh_degree)


def label_scene(ply: str | Path, scene: str | Path, out: str | Path, images: str = "images",
                every: int = 1, threshold: float = 0.5, model_name: str = MODEL,
                backend: str = "torch") -> tuple[Tensor, dict[int, str]]:
    """The whole step: photos vote, a report is printed, and the files above are written to `out`.

    Returns the class of every Gaussian (-1 = none) and the names of the classes that were found,
    most Gaussians first."""
    device = "cuda" if torch.cuda.is_available() else "cpu"
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    gaussians = load_ply(ply)[0].to(device)
    for p in gaussians.params.values():
        p.requires_grad_(False)                                 # the scene itself stays as it is

    img_dir = Path(scene) / images
    cams = read_model(find_sparse_dir(scene)).to_cameras()[::every]
    # Every 8th photo does not vote. We use those to check the result on views it has not seen.
    check_ids = set(range(0, len(cams), 8)) if len(cams) > 8 else set()
    print(f"{len(gaussians):,} Gaussians, {len(cams) - len(check_ids)} photos vote, "
          f"{len(check_ids)} are kept for checking ({device}, {backend} renderer)")
    processor, model = load_model(model_name, device)

    def load(cam: Camera) -> tuple[Camera, Image.Image, Tensor]:
        photo = Image.open(img_dir / cam.name).convert("RGB")
        cam = cam.scaled(photo.width / cam.width).to(device)
        cam.width, cam.height = photo.size
        classes = classes_of_photo(photo, processor, model, threshold)
        return cam, photo, torch.from_numpy(classes).to(device)

    # ---- vote --------------------------------------------------------------------------------
    votes = torch.zeros(len(gaussians), NUM_CLASSES + 1, device=device)
    voters = [c for i, c in enumerate(cams) if i not in check_ids]
    t0 = time.time()
    for n, cam in enumerate(voters, 1):
        cam, _, class_map = load(cam)
        count_votes(gaussians, cam, class_map, votes, backend)
        if n % 10 == 0 or n == len(voters):
            print(f"  {n}/{len(voters)} photos, {(time.time() - t0) / n:.2f} s each", flush=True)
    label, share = pick_labels(votes)

    # ---- report ------------------------------------------------------------------------------
    names = model.config.id2label
    counts = torch.bincount(label[label >= 0], minlength=NUM_CLASSES)
    classes = [c for c in counts.argsort(descending=True).tolist() if counts[c] > 0]
    print(f"\n{'class':<22} {'Gaussians':>10}  {'mean share of votes':>19}")
    for c in classes:
        print(f"{clean_name(names[c]):<22} {counts[c]:>10,}  {share[label == c].mean():>19.2f}")
    print(f"{'(unlabelled)':<22} {(label < 0).sum():>10,}")

    # ---- check on the photos that did not vote -----------------------------------------------
    same = labelled = 0
    shown = sorted(check_ids)[::max(1, len(check_ids) // 4)][:4]
    # For drawing: one "segment" per class, numbered class + 1, in the colours of classes.ply.
    legend = classes + [c for c in range(NUM_CLASSES) if c not in classes]
    legend = [Segment(c + 1, c, clean_name(names[c]), 1.0, c < NUM_THINGS) for c in legend]
    for i in sorted(check_ids):
        cam, photo, seen = load(cams[i])
        from_3d = render_labels(gaussians, label, cam, backend)
        both = (seen != UNLABELLED) & (from_3d != UNLABELLED)
        same += int((seen == from_3d)[both].sum())
        labelled += int(both.sum())
        if i in shown:
            left = draw_segments(photo, seen.cpu().numpy() + 1, legend, False)     # photo | 2D
            right = draw_segments(photo, from_3d.cpu().numpy() + 1, legend, False) # photo | 3D
            sheet = Image.new("RGB", (3 * photo.width, photo.height))
            sheet.paste(left, (0, 0))
            sheet.paste(right.crop((photo.width, 0, 2 * photo.width, photo.height)), (2 * photo.width, 0))
            sheet.save(out / f"check_{Path(cam.name).stem}.png")
    if labelled:
        print(f"\nOn {len(check_ids)} photos that did not vote, the 3D labels agree with the model on "
              f"{100 * same / labelled:.1f}% of the pixels both label.\n"
              "This is not an accuracy: where they differ, often it is the single photo that is wrong. "
              "Look at check_*.png.")

    save_ply(gaussians, out / "scene_labels.ply",
             extra={"label": label.cpu().numpy(), "label_share": share.cpu().numpy()})
    save_ply(paint_by_class(gaussians, label, classes), out / "classes.ply")
    print(f"Wrote classes.ply, scene_labels.ply and check_*.png to {out}")
    return label.cpu(), {c: clean_name(names[c]) for c in classes}


def main():
    ap = argparse.ArgumentParser(description="Vote photo labels onto the Gaussians of a trained scene.")
    ap.add_argument("ply", help="the trained scene.ply")
    ap.add_argument("scene", help="the folder it was trained on: photos and COLMAP poses (sparse/)")
    ap.add_argument("--images", default="images", help="photo subfolder, e.g. images_4")
    ap.add_argument("--every", type=int, default=1, help="use every Nth photo, for a quicker try")
    ap.add_argument("--threshold", type=float, default=0.5, help="as in segment.py")
    ap.add_argument("--model", default=MODEL)
    ap.add_argument("--backend", choices=["torch", "gsplat"], default="torch")
    ap.add_argument("--out", default="outputs/labels")
    args = ap.parse_args()
    label_scene(args.ply, args.scene, args.out, args.images, args.every, args.threshold, args.model,
                args.backend)


if __name__ == "__main__":
    main()
