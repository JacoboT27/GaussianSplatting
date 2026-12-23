"""Download one scene of the Mip-NeRF 360 dataset (Barron et al., 2022).

The official archive is a single 12.5 GB zip with all scenes. A zip file keeps its table of
contents at the end, and Google's storage server supports HTTP range requests, so we read only
the table of contents and then fetch just the files of the scene we want. For one scene at
quarter resolution that is about 100-300 MB instead of 12.5 GB.

Each scene comes with COLMAP camera poses already computed (`sparse/0`), so you can train
without running COLMAP yourself.

Usage:
    python scripts/download_data.py --scene garden --out data
    python scripts/download_data.py --list

Works on Windows, macOS and Linux (standard library only).
"""

from __future__ import annotations

import argparse
import io
import sys
import urllib.request
import zipfile
from pathlib import Path

URLS = {
    "main": "https://storage.googleapis.com/gresearch/refraw360/360_v2.zip",
    "extra": "https://storage.googleapis.com/gresearch/refraw360/360_extra_scenes.zip",
}
SCENES = {
    "bicycle": "main", "bonsai": "main", "counter": "main", "garden": "main",
    "kitchen": "main", "room": "main", "stump": "main",
    "flowers": "extra", "treehill": "extra",
}


class HttpRangeFile(io.RawIOBase):
    """A read-only, seekable file object backed by HTTP range requests."""

    def __init__(self, url: str):
        self.url, self.pos = url, 0
        with urllib.request.urlopen(urllib.request.Request(url, method="HEAD")) as r:
            self.size = int(r.headers["Content-Length"])

    def seekable(self): return True
    def readable(self): return True
    def tell(self): return self.pos

    def seek(self, offset, whence=io.SEEK_SET):
        self.pos = {io.SEEK_SET: 0, io.SEEK_CUR: self.pos, io.SEEK_END: self.size}[whence] + offset
        return self.pos

    def read(self, n=-1):
        if n is None or n < 0:
            n = self.size - self.pos
        if n == 0 or self.pos >= self.size:
            return b""
        end = min(self.pos + n, self.size) - 1
        req = urllib.request.Request(self.url, headers={"Range": f"bytes={self.pos}-{end}"})
        with urllib.request.urlopen(req) as r:
            data = r.read()
        self.pos += len(data)
        return data

    def readinto(self, b):
        data = self.read(len(b))
        b[:len(data)] = data
        return len(data)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--scene", default="garden", choices=sorted(SCENES))
    ap.add_argument("--out", default="data")
    ap.add_argument("--resolution", default="images_4",
                    choices=["images", "images_2", "images_4", "images_8"],
                    help="images = full resolution (~5K px wide); images_4 = quarter (~1.3K), the usual benchmark setting")
    ap.add_argument("--list", action="store_true", help="list the available scenes and exit")
    args = ap.parse_args()

    if args.list:
        print("\n".join(sorted(SCENES)))
        return

    url = URLS[SCENES[args.scene]]
    print(f"Reading the archive's table of contents from {url} ...")
    zf = zipfile.ZipFile(io.BufferedReader(HttpRangeFile(url), buffer_size=1 << 20))
    wanted = [m for m in zf.infolist() if not m.is_dir() and (
        m.filename.startswith(f"{args.scene}/{args.resolution}/")
        or m.filename.startswith(f"{args.scene}/sparse/")
        or m.filename == f"{args.scene}/poses_bounds.npy")]
    if not wanted:
        sys.exit(f"Scene {args.scene!r} not found in the archive")

    total = sum(m.file_size for m in wanted)
    print(f"Downloading {len(wanted)} files, {total / 1e6:.0f} MB, into {args.out}/{args.scene}")
    done = 0
    for m in wanted:
        target = Path(args.out) / m.filename
        target.parent.mkdir(parents=True, exist_ok=True)
        with zf.open(m) as src, open(target, "wb") as dst:
            dst.write(src.read())
        done += m.file_size
        print(f"\r  {done / total:6.1%}", end="", flush=True)
    print(f"\nDone. Train with:\n  python main.py {Path(args.out) / args.scene} --images {args.resolution}")


if __name__ == "__main__":
    main()
