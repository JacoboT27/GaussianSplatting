"""Step 1 of labelling the scene: find the objects in ONE photo. No 3D yet.

The model is Mask2Former, trained by Meta on COCO-panoptic. "Panoptic" means every pixel gets
two answers at once:
  * a class: one of 133 names. 80 are countable "things" (chair, cup, person), 53 are
    uncountable "stuff" (wall, floor, sky);
  * a segment number, so two chairs are two segments with the same class. Stuff has no
    instances, so all the wall in a photo is one segment.
Pixels where the model is not confident stay unlabelled (segment 0).

How it works, in one paragraph: 200 learned "queries" each look at the whole photo and propose
one soft mask plus one class (or "nothing here"). We drop the unsure proposals, and every pixel
goes to the proposal that claims it most strongly.

We use a trained model here instead of writing our own: training it needs 118,000 hand-labelled
photos. Our own part is the next step, carrying these 2D labels over to the 3D Gaussians.

Run (the first run downloads the model, about 870 MB):
    pip install transformers scipy
    python -m splat.semantics.segment "path/to/photo.jpg"

Prints a table of what was found and writes outputs/segment/<photo name>.png:
the photo on the left, the coloured and named segments on the right.
"""

from __future__ import annotations

import argparse
import colorsys
import difflib
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont, ImageOps

MODEL = "facebook/mask2former-swin-large-coco-panoptic"
NUM_THINGS = 80        # in this model, classes 0-79 are things and 80-132 are stuff


@dataclass
class Segment:
    id: int            # the value of this segment's pixels in the segment map
    class_id: int      # 0-132
    name: str
    score: float       # the model's confidence in the class, 0-1
    is_thing: bool


def load_model(name: str = MODEL, device: str | None = None):
    from transformers import AutoImageProcessor, Mask2FormerForUniversalSegmentation, logging
    # Hides a long report about two "missing" weights, of a layer this model never uses.
    logging.set_verbosity_error()
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    # The library would squash every photo to 384x384. Keeping the proportions, with a short side
    # of up to 800 pixels, finds clearly more small objects.
    processor = AutoImageProcessor.from_pretrained(name, size={"shortest_edge": 800, "longest_edge": 1333})
    model = Mask2FormerForUniversalSegmentation.from_pretrained(name).to(device).eval()
    return processor, model


@torch.no_grad()
def segment_photo(photo: Image.Image, processor, model,
                  threshold: float = 0.5) -> tuple[np.ndarray, list[Segment]]:
    """Returns the segment map, (height, width) integers with 0 = unlabelled, and its segments."""
    inputs = processor(images=photo, return_tensors="pt").to(model.device)
    out = model(**inputs)
    class_probs = out.class_queries_logits[0].softmax(-1)          # (200 queries, 133 classes + "nothing")
    mask_logits = out.masks_queries_logits[0]                      # (200 queries, small h, small w)
    return merge_proposals(class_probs, mask_logits, (photo.height, photo.width),
                           model.config.id2label, threshold)


def merge_proposals(class_probs: torch.Tensor, mask_logits: torch.Tensor, size: tuple[int, int],
                    names: dict[int, str], threshold: float = 0.5) -> tuple[np.ndarray, list[Segment]]:
    """200 overlapping proposals -> exactly one segment (or none) per pixel.

    We do this step ourselves. The transformers library has a function for it, but in version
    5.27 it can give two different objects the same number after it joins two patches of stuff.
    """
    # 1. Keep the proposals that are confident about a real class (the last class is "nothing").
    scores, classes = class_probs.max(-1)
    keep = (classes < class_probs.shape[-1] - 1) & (scores > threshold)
    scores, classes = scores[keep], classes[keep]
    seg_map = torch.zeros(size, dtype=torch.int32, device=mask_logits.device)
    if len(scores) == 0:
        return seg_map.cpu().numpy(), []

    # 2. Enlarge their masks to the photo's size. Each pixel goes to the strongest claim,
    #    where claim = confidence in the class x probability that the pixel is in the mask.
    masks = torch.nn.functional.interpolate(mask_logits[keep][None], size=size, mode="bilinear",
                                            align_corners=False)[0].sigmoid()
    winner = (scores[:, None, None] * masks).argmax(0)

    # 3. Number the winners.
    segments: list[Segment] = []
    stuff_segment: dict[int, Segment] = {}                         # stuff class -> its one segment
    for k in range(len(scores)):
        inside = masks[k] >= 0.5
        won = (winner == k) & inside
        # A proposal that lost over 20% of its mask to others is usually a duplicate: drop it.
        if won.sum() == 0 or won.sum() < 0.8 * inside.sum():
            continue
        c, score = int(classes[k]), float(scores[k])
        if c in stuff_segment:                                     # another patch of the same wall
            seg = stuff_segment[c]
            seg.score = max(seg.score, score)
        else:
            seg = Segment(len(segments) + 1, c, clean_name(names[c]), score, c < NUM_THINGS)
            segments.append(seg)
            if not seg.is_thing:
                stuff_segment[c] = seg
        seg_map[won] = seg.id
    return seg_map.cpu().numpy(), segments


def class_names(model_name: str = MODEL) -> dict[int, str]:
    """The names the model knows. Reads only its small settings file, not the 870 MB of weights."""
    from transformers import AutoConfig
    return {i: clean_name(n) for i, n in AutoConfig.from_pretrained(model_name).id2label.items()}


def find_classes(wanted: list[str], names: dict[int, str]) -> list[int]:
    """Class names typed by a person -> class numbers. Raises ValueError with a hint on a typo."""
    by_name = {n.lower(): i for i, n in names.items()}
    found = []
    for name in dict.fromkeys(w.strip().lower() for w in wanted):
        if name in by_name:
            found.append(by_name[name])
            continue
        close = difflib.get_close_matches(name, by_name, n=3)
        hint = f"Did you mean {' or '.join(close)}?" if close else f"It knows: {', '.join(sorted(by_name))}."
        raise ValueError(f"The model has no class called '{name}'. {hint}")
    return found


def clean_name(name: str) -> str:
    """COCO's raw names look like 'wall-other-merged': drop the bookkeeping suffixes."""
    return name.replace("-merged", "").replace("-other", "").replace("-stuff", "")


def segment_colour(i: int) -> np.ndarray:
    """RGB in 0-1. Stepping the hue by the golden ratio keeps consecutive colours far apart."""
    return np.array(colorsys.hsv_to_rgb((i * 0.618) % 1.0, 0.75, 1.0))


def draw_segments(photo: Image.Image, seg_map: np.ndarray, segments: list[Segment],
                  numbered: bool = True) -> Image.Image:
    """The photo next to the same photo with every segment tinted and named."""
    rgb = np.asarray(photo, dtype=np.float32)
    # Unlabelled pixels stay dark grey, so gaps are easy to see.
    tinted = np.repeat(rgb.mean(axis=2, keepdims=True), 3, axis=2) * 0.4
    for i, s in enumerate(segments):
        mask = seg_map == s.id
        tinted[mask] = 0.45 * rgb[mask] + 0.55 * 255 * segment_colour(i)
    right = Image.fromarray(tinted.astype(np.uint8))

    draw = ImageDraw.Draw(right)
    font = ImageFont.load_default(size=max(12, min(photo.size) // 35))
    for s in segments:
        ys, xs = np.nonzero(seg_map == s.id)
        if len(xs) == 0:
            continue
        # Put the name on the segment's own pixel closest to its centre. The centre itself can
        # fall outside the segment, for example in the hole of a ring.
        k = np.argmin((xs - xs.mean()) ** 2 + (ys - ys.mean()) ** 2)
        draw.text((int(xs[k]), int(ys[k])), f"{s.id} {s.name}" if numbered else s.name, font=font, anchor="mm",
                  fill=(255, 255, 255), stroke_width=2, stroke_fill=(0, 0, 0))

    both = Image.new("RGB", (2 * photo.width, photo.height))
    both.paste(photo, (0, 0))
    both.paste(right, (photo.width, 0))
    return both


def main():
    ap = argparse.ArgumentParser(description="Find the objects in one photo.")
    ap.add_argument("photo")
    ap.add_argument("--out", default="outputs/segment")
    ap.add_argument("--threshold", type=float, default=0.5,
                    help="drop proposals less confident than this; lower finds more, with more mistakes")
    ap.add_argument("--model", default=MODEL)
    args = ap.parse_args()

    # Phones store "this photo is rotated" as a note in the file; apply it before anything else.
    photo = ImageOps.exif_transpose(Image.open(args.photo)).convert("RGB")
    processor, model = load_model(args.model)
    print(f"Running {args.model} on {model.device} ...")
    seg_map, segments = segment_photo(photo, processor, model, args.threshold)

    print(f"\n{'id':>3}  {'class':<20} {'kind':<6} {'score':>5}  {'% of photo':>10}")
    share = {s.id: 100 * float((seg_map == s.id).mean()) for s in segments}
    for s in sorted(segments, key=lambda s: -share[s.id]):
        kind = "thing" if s.is_thing else "stuff"
        print(f"{s.id:>3}  {s.name:<20} {kind:<6} {s.score:>5.2f}  {share[s.id]:>10.1f}")
    print(f"     {'(unlabelled)':<20} {'':<6} {'':>5}  {100 * float((seg_map == 0).mean()):>10.1f}")

    out = Path(args.out) / f"{Path(args.photo).stem}.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    draw_segments(photo, seg_map, segments).save(out)
    print(f"\nWrote {out}")


if __name__ == "__main__":
    main()
