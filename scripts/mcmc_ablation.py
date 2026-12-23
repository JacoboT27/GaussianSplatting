"""Compare MCMC settings at 1,000 steps (of a 2,000-step schedule) and print one table.

Each variant runs examples/05_train_mcmc.py in turn, so the numbers match what that script
prints. Expect about 6 to 9 minutes per variant on an RTX 5070.

    python scripts/mcmc_ablation.py data/bonsai

Reference: step 7 (examples/04_train_real_scene.py --steps 2000) reached 25.20 dB / SSIM 0.849
at step 1,000.
"""

import argparse
import re
import subprocess
import sys
import time
from pathlib import Path

VARIANTS = [
    ("A", "MCMC with the fixes, defaults (start 100k, opacity 0.5)", []),
    ("B", "start opacity 0.1", ["--init-opacity", "0.1"]),
    ("C", "start opacity 0.1, start at 150k (relocation only)", ["--init-opacity", "0.1", "--init-points", "150000"]),
    ("D", "start opacity 0.1, no regularisers", ["--init-opacity", "0.1", "--no-reg"]),
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("scene")
    ap.add_argument("--images", default="images_8")
    ap.add_argument("--steps", type=int, default=2000, help="schedule length")
    ap.add_argument("--stop-at", type=int, default=1000)
    ap.add_argument("--only", default=None, help="run only these variants, e.g. AB")
    ap.add_argument("extra", nargs=argparse.REMAINDER, help="passed on to every run (after --)")
    args = ap.parse_args()
    extra = [a for a in args.extra if a != "--"]
    script = Path(__file__).resolve().parent.parent / "examples" / "05_train_mcmc.py"

    rows = []
    for key, label, flags in VARIANTS:
        if args.only and key not in args.only:
            continue
        out = Path("outputs") / "mcmc_ablation" / key
        cmd = [sys.executable, str(script), args.scene, "--images", args.images,
               "--steps", str(args.steps), "--stop-at", str(args.stop_at),
               "--eval-every", str(args.stop_at), "--out", str(out), *flags, *extra]
        print(f"\n=== {key}: {label}\n{' '.join(cmd)}", flush=True)
        t0 = time.time()
        log = subprocess.run(cmd, capture_output=True, text=True)
        text = log.stdout + log.stderr
        (out / "run.txt").parent.mkdir(parents=True, exist_ok=True)
        (out / "run.txt").write_text(text)
        held = re.findall(r"held-out: PSNR ([\d.na]+) dB\s+SSIM ([\d.na]+)", text)
        speed = re.findall(r"([\d.]+) s/step", text)
        count = re.findall(r"with (\d+) Gaussians", text)
        nan = "yes" if re.search(r"loss nan", text) else "no"
        if log.returncode != 0 or not held:
            print(text[-2000:])
            rows.append((key, label, "failed", "", "", "", ""))
            continue
        rows.append((key, label, held[-1][0], held[-1][1], count[-1] if count else "?",
                     speed[-1] if speed else "?", nan))
        print(f"    PSNR {held[-1][0]} dB, SSIM {held[-1][1]}  ({(time.time() - t0) / 60:.1f} min)", flush=True)

    print(f"\nHeld-out at step {args.stop_at} of a {args.steps}-step schedule")
    print("| run | setting | PSNR dB | SSIM | Gaussians | s/step | NaN |")
    print("| --- | --- | --- | --- | --- | --- | --- |")
    print("| ref | step 7, no densification (your earlier run) | 25.20 | 0.849 | 150000 | 0.52 | no |")
    for r in rows:
        print("| " + " | ".join(r) + " |")


if __name__ == "__main__":
    main()
