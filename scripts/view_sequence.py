#!/usr/bin/env python3
"""Look at a processed KITTI sequence.

Top panel: tracked points coloured by the epipolar (Sampson) distance for frames t -> t+1
(green = consistent with a static world, red = violation). Bottom panel: the depth-consistency
z-score for frames t -> t+gap. Ground-truth boxes: orange = moving, grey = static,
magenta = lead vehicle. Optional flow arrows (t -> t+1) on the top panel: key f or --flow.

Interactive:  python scripts/view_sequence.py --seq 5
              keys: d / space = next frame, a = previous, f = flow arrows, q = quit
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


def flow(d, f):
    """Positions at frame f and the same tracks at f+1 (tracks that survive one frame)."""
    m0, m1 = d["frame"] == f, d["frame"] == f + 1
    t0, t1 = d["tid"][m0], d["tid"][m1]
    order = np.argsort(t1)
    j = np.clip(np.searchsorted(t1[order], t0), 0, max(len(t1) - 1, 0))
    if len(t1) == 0:
        return np.zeros((0, 2)), np.zeros((0, 2))
    hit = t1[order][j] == t0
    p0 = np.c_[d["x"][m0], d["y"][m0]][hit]
    p1 = np.c_[d["x"][m1], d["y"][m1]][order][j][hit]
    return p0, p1


def draw(seq, f, d, labels, tau, kappa, gap, arrows=False, arrow_scale=2.0, old_z=False):
    img = kitti.load_image(seq, f, 2, gray=False)
    top, bot = img.copy(), img.copy()
    m = d["frame"] == f
    pts = np.c_[d["x"][m], d["y"][m]]
    samp = d["samp_1"][m]
    rho, se, sc, z = d[f"rho_{gap}"][m], d[f"rho_se_{gap}"][m], d[f"scale_{gap}"][m], d["z"][m]
    if old_z:  # mid-term noise model: 0.5 px disparity noise everywhere
        sig_s = 0.5 / (float(d["fx"]) * float(d["baseline"]))
    else:      # robust model (as in evaluate.py): noise grows with local disparity spread, no holes
        sig_s = np.sqrt(0.25 + np.nan_to_num(d["dspread"][m], nan=np.inf) ** 2) / (
            float(d["fx"]) * float(d["baseline"]))
    zs = np.abs((rho / sc - 1 / z) / np.sqrt((se * 0.5 / sc) ** 2 + sig_s ** 2))
    if not old_z:
        zs[d["dvalid"][m] < 20] = np.nan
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
    if arrows:  # flow t -> t+1, lengthened by arrow_scale so slow points stay visible
        p0, p1 = flow(d, f)
        for a, b in zip(p0, p0 + arrow_scale * (p1 - p0)):
            cv2.arrowedLine(top, (int(a[0]), int(a[1])), (int(b[0]), int(b[1])), (255, 255, 0), 1,
                            cv2.LINE_AA, tipLength=0.3)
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
    ap.add_argument("--flow", action="store_true", help="draw flow arrows t -> t+1 on the top panel")
    ap.add_argument("--arrow-scale", type=float, default=2.0, help="arrow length / true flow")
    ap.add_argument("--old-z", action="store_true", help="mid-term depth noise model in the bottom panel")
    ap.add_argument("--save", default="")
    args = ap.parse_args()
    d = np.load(os.path.join(CACHE, f"seq{args.seq:04d}.npz"))
    labels = kitti.load_labels(args.seq)
    n = int(d["frame"].max()) + 1
    f, arrows = args.frame, args.flow
    if args.save:
        cv2.imwrite(args.save, draw(args.seq, f, d, labels, args.tau, args.kappa, args.gap,
                                    arrows, args.arrow_scale, args.old_z))
        return
    while True:
        cv2.imshow("MR project viewer", draw(args.seq, f, d, labels, args.tau, args.kappa, args.gap,
                                             arrows, args.arrow_scale, args.old_z))
        k = cv2.waitKey(0) & 0xFF
        if k in (ord("q"), 27):
            break
        if k == ord("f"):
            arrows = not arrows
            continue
        f = max(0, f - 1) if k == ord("a") else min(n - 1, f + 1)


if __name__ == "__main__":
    main()
