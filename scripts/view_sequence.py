#!/usr/bin/env python3
"""Look at a processed KITTI sequence.

Top panel: tracked points coloured by the epipolar (Sampson) distance for frames t -> t+1
(green = consistent with a static world, red = violation). Bottom panel: the depth-consistency
z-score for frames t -> t+gap. Ground-truth boxes: orange = moving, grey = static,
magenta = lead vehicle.

Interactive:  python scripts/view_sequence.py --seq 5
              keys: d / space = next frame, a = previous, q = quit
Save a frame: python scripts/view_sequence.py --seq 5 --frame 120 --save results/qual.png
Needs the cache from scripts/process_sequence.py and the images.
"""
import argparse
import os
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
import kitti  # noqa: E402

CACHE = os.environ.get("MR_CACHE", "/media/navanshu/crucial/MR_project/cache")


def colour(v, lo, hi):
    """Map v (log-scaled between lo and hi) to green -> yellow -> red (BGR)."""
    a = np.clip((np.log10(np.maximum(v, 1e-6)) - np.log10(lo)) / (np.log10(hi) - np.log10(lo)), 0, 1)
    return np.stack([np.zeros_like(a), 255 * np.minimum(1, 2 * (1 - a)), 255 * np.minimum(1, 2 * a)], 1)


def draw(seq, f, d, labels, tau, kappa, gap):
    img = kitti.load_image(seq, f, 2, gray=False)
    top, bot = img.copy(), img.copy()
    m = d["frame"] == f
    pts = np.c_[d["x"][m], d["y"][m]]
    samp = d["samp_1"][m]
    sig_s = 0.5 / (float(d["fx"]) * float(d["baseline"]))
    rho, se, sc, z = d[f"rho_{gap}"][m], d[f"rho_se_{gap}"][m], d[f"scale_{gap}"][m], d["z"][m]
    zs = np.abs((rho / sc - 1 / z) / np.sqrt((se * 0.5 / sc) ** 2 + sig_s ** 2))
    for o in labels.get(f, []):
        if o.type == "DontCare":
            continue
        x1, y1, x2, y2 = o.bbox.astype(int)
        inside = (pts[:, 0] >= x1) & (pts[:, 0] <= x2) & (pts[:, 1] >= y1) & (pts[:, 1] <= y2)
        is_lead = np.any(d["lead"][m][inside])
        is_mov = np.any(d["label"][m][inside] == 1)
        c = (255, 0, 255) if is_lead else (0, 140, 255) if is_mov else (160, 160, 160)
        for im in (top, bot):
            cv2.rectangle(im, (x1, y1), (x2, y2), c, 2)
    ok1 = np.isfinite(samp)
    for (x, y), c in zip(pts[ok1], colour(samp[ok1], tau / 10, tau * 10)):
        cv2.circle(top, (int(x), int(y)), 3, tuple(int(v) for v in c), -1)
    ok2 = np.isfinite(zs)
    for (x, y), c in zip(pts[ok2], colour(zs[ok2], kappa / 4, kappa * 4)):
        cv2.circle(bot, (int(x), int(y)), 3, tuple(int(v) for v in c), -1)
    cv2.putText(top, f"seq {seq:04d} frame {f}: epipolar (Sampson, t->t+1)", (10, 25),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
    cv2.putText(bot, f"depth consistency |z| (t->t+{gap})", (10, 25),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
    return np.vstack([top, bot])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seq", type=int, default=5)
    ap.add_argument("--frame", type=int, default=0)
    ap.add_argument("--tau", type=float, default=1.0, help="Sampson threshold (px^2) at yellow")
    ap.add_argument("--kappa", type=float, default=4.0, help="depth z-score at yellow")
    ap.add_argument("--gap", type=int, default=4, choices=[1, 2, 4])
    ap.add_argument("--save", default="")
    args = ap.parse_args()
    d = np.load(os.path.join(CACHE, f"seq{args.seq:04d}.npz"))
    labels = kitti.load_labels(args.seq)
    n = int(d["frame"].max()) + 1
    f = args.frame
    if args.save:
        cv2.imwrite(args.save, draw(args.seq, f, d, labels, args.tau, args.kappa, args.gap))
        return
    while True:
        cv2.imshow("MR project viewer", draw(args.seq, f, d, labels, args.tau, args.kappa, args.gap))
        k = cv2.waitKey(0) & 0xFF
        if k in (ord("q"), 27):
            break
        f = max(0, f - 1) if k == ord("a") else min(n - 1, f + 1)


if __name__ == "__main__":
    main()
