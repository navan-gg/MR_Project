#!/usr/bin/env python3
"""Flow-vector bound (FVB) of Kundu, Krishna and Sivaswamy (IROS 2009) as a second baseline
(to_do item 10).

Implemented from the published method as we understand it; CHECK AGAINST THE PAPER before
quoting it (we had no copy). Kundu et al. detect moving points from a camera with known
odometry using two constraints:
  1. epipolar: the point must lie on the epipolar line of its earlier position;
  2. flow-vector bound: along the epipolar line, a static point at depth Z in [Z_MIN, inf) can
     only move between the projection of the point at infinity (pure rotation, Z = inf) and that
     of the point at Z_MIN. A point outside that segment cannot be static at any allowed depth.
     This catches the degenerate motion along the epipolar line (e.g. an object that moves
     away from us faster than we approach it) that the epipolar test cannot see.
The camera motion comes from the OXTS poses (the "odometry" in Kundu et al.), so both the
epipolar line and the FVB segment are those of the OXTS-based F (samp_orc in the cache). The
paper combines the two in a Bayesian filter over frames; we report the two-frame test and
persistence over 5 frames, the same reductions used for our own tests.

For every frame pair (t, t+g), g in {1, 2, 4}, writes the squared distance (px^2) of the point's
position along the epipolar line outside the FVB segment (0 inside) to
<MR_CACHE>_kundu/seqXXXX.npz as fvb_g, in the row order of the cache. `evaluate.py --kundu` adds
the methods.

  python scripts/kundu.py --workers 8
"""
import argparse
import os
import sys
import time
from functools import partial
from multiprocessing import Pool

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
import geometry as G  # noqa: E402
import kitti  # noqa: E402

CACHE = os.environ.get("MR_CACHE", "/media/navanshu/crucial/MR_project/cache")
CACHE_CT = os.environ.get("MR_CACHE_CT", CACHE + "_cotracker")
GAPS = (1, 2, 4)
Z_MIN = 2.0   # m, nearest allowed depth of a static point (camera is 1.65 m above the road)


def out_dir(tracker):
    return (CACHE_CT if tracker == "cotracker" else CACHE).rstrip("/\\") + "_kundu"


def fvb_violation(K, R, t, p1, p2, z_min=Z_MIN):
    """Squared px distance of p2, measured along the epipolar line, outside the segment between
    the projections of the static point at depth z_min and at infinity."""
    Kinv = np.linalg.inv(K)
    # a static point must be at least z_min in front of both cameras: with forward motion t_z < 0,
    # so its depth in camera 1 is at least z_min - t_z (else the z_min end of the segment would
    # lie behind camera 2 and flip the segment)
    z_min = z_min + max(0.0, -float(t[2]))
    a = (G.hom(p1) @ Kinv.T) @ R.T           # R K^-1 x1 (direction of the ray in camera 2)
    q_inf = a @ K.T
    q_inf = q_inf[:, :2] / q_inf[:, 2:3]      # Z = inf: pure rotation
    X = z_min * a + t
    q_min = X @ K.T
    q_min = q_min[:, :2] / q_min[:, 2:3]
    behind = X[:, 2] <= 1e-6                   # z_min point behind camera 2: segment unbounded
    d = q_min - q_inf
    L2 = np.sum(d * d, axis=1)
    s = np.sum((p2 - q_inf) * d, axis=1) / np.maximum(L2, 1e-12)  # 0 at infinity, 1 at z_min
    L = np.sqrt(L2)
    out = np.where(s < 0, s * L, np.where(s > 1, (s - 1) * L, 0.0)) ** 2
    out[behind & (s > 0)] = 0.0
    out[L < 1e-6] = 0.0                       # no translation: no bound along the line
    return out


def process(seq, tracker="klt"):
    t0 = time.time()
    d = np.load(os.path.join(CACHE_CT if tracker == "cotracker" else CACHE, f"seq{seq:04d}.npz"))
    calib = kitti.load_calib(seq)
    K = calib.K
    t2 = np.linalg.inv(K) @ calib.P2[:, 3]
    T = kitti.camera_poses(seq, calib)
    fr, tid = d["frame"], d["tid"]
    xy = np.c_[d["x"], d["y"]].astype(np.float64)
    n = len(fr)
    out = {f"fvb_{g}": np.full(n, np.nan, np.float32) for g in GAPS}
    starts = np.r_[0, np.flatnonzero(np.diff(fr)) + 1, n]
    rows_of = {int(fr[a]): np.arange(a, b) for a, b in zip(starts[:-1], starts[1:])}
    for f, r1 in rows_of.items():
        for g in GAPS:
            r2 = rows_of.get(f + g)
            if r2 is None:
                continue
            _, i1, i2 = np.intersect1d(tid[r1], tid[r2], return_indices=True)
            if not len(i1):
                continue
            a, b = r1[i1], r2[i2]
            _, R, t = G.oracle_F(K, T[f], T[f + g], t2)
            out[f"fvb_{g}"][a] = fvb_violation(K, R, t, xy[a], xy[b])
    os.makedirs(out_dir(tracker), exist_ok=True)
    np.savez_compressed(os.path.join(out_dir(tracker), f"seq{seq:04d}.npz"), **out)
    return seq, n, time.time() - t0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seqs", default=",".join(str(s) for s in range(21)))
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--tracker", choices=["klt", "cotracker"], default="klt")
    a = ap.parse_args()
    seqs = sorted((int(s) for s in a.seqs.split(",")), key=lambda s: -kitti.n_frames(s))
    with Pool(a.workers) as pool:
        for seq, n, dt in pool.imap_unordered(partial(process, tracker=a.tracker), seqs):
            print(f"seq {seq:04d}: {n} rows, {dt:.0f}s", flush=True)


if __name__ == "__main__":
    main()
