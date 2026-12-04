#!/usr/bin/env python3
"""5-point essential matrix instead of F (to_do item 9).

K is known on KITTI, so the two-view model can be the essential matrix (5 dof) instead of F
(7 dof). This script reuses the tracked points stored in the cache (no re-tracking, no stereo)
and recomputes, for every frame pair (t, t+g), g in {1, 2, 4}:
  - E with RANSAC + LMedS refit (cv2.findEssentialMat, same 1 px threshold as F; USAC gives
    no E in OpenCV 5.1 here), the Sampson distance of
    every point under F_E = K^-T E K^-1 (px^2, as everywhere), and the inlier mask;
  - the pose from E and the inverse depth from motion with its metric scale, exactly as
    process_sequence.py does from F (median of rho * Z_stereo over inliers with Z < 40 m).
Pairs where the camera is stopped (median flow < 0.5 px) keep the homography from the cache.
Writes <MR_CACHE>_essential/seqXXXX.npz with samp_g, inl_g, kind_g, rho_g, rho_se_g, scale_g in
the row order of the cache; `evaluate.py --model essential` swaps them in.

  python scripts/essential.py --workers 8 [--tracker cotracker]
"""
import argparse
import os
import sys
import time
from functools import partial
from multiprocessing import Pool

import cv2
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
import geometry as G  # noqa: E402
import kitti  # noqa: E402

CACHE = os.environ.get("MR_CACHE", "/media/navanshu/crucial/MR_project/cache")
CACHE_CT = os.environ.get("MR_CACHE_CT", CACHE + "_cotracker")
GAPS = (1, 2, 4)
THRESH = 1.0          # px, same as the F threshold in geometry.estimate_motion
STATIONARY_PX = 0.5   # same rule as geometry.estimate_motion


def out_dir(tracker):
    return (CACHE_CT if tracker == "cotracker" else CACHE).rstrip("/\\") + "_essential"


def estimate_E(p1, p2, K):
    """Essential-matrix analogue of geometry.estimate_motion for a moving camera."""
    # USAC (MAGSAC++ and the others) returns no E at all in OpenCV 5.1 on Windows, so: RANSAC
    # with the same 1 px threshold, then a LMedS 5-point refit on its inliers (the counterpart of
    # the 8-point refit of F). The robust estimator therefore differs from the F pipeline.
    try:
        E, mask = cv2.findEssentialMat(p1, p2, K, cv2.RANSAC, 0.999, THRESH, maxIters=10000)
    except cv2.error:
        return None
    if E is None or E.shape[0] < 3:
        return None
    E = E[:3]  # several solutions are stacked as (3k, 3): take the first
    inl = mask.ravel().astype(bool)
    if inl.sum() >= 8:
        try:
            E2, _ = cv2.findEssentialMat(p1[inl], p2[inl], K, cv2.LMEDS, 0.999, THRESH)
            if E2 is not None and E2.shape[0] >= 3:
                E = E2[:3]
        except cv2.error:
            pass
    Kinv = np.linalg.inv(K)
    F = Kinv.T @ E @ Kinv
    return E, F / np.linalg.norm(F), inl


def process(seq, tracker="klt"):
    cv2.setNumThreads(1)
    t0 = time.time()
    d = np.load(os.path.join(CACHE_CT if tracker == "cotracker" else CACHE, f"seq{seq:04d}.npz"))
    K = kitti.load_calib(seq).K
    fr, tid = d["frame"], d["tid"]
    xy = np.c_[d["x"], d["y"]].astype(np.float64)
    z = d["z"].astype(np.float64)
    n = len(fr)
    out = {}
    for g in GAPS:
        # start from the cache: homography pairs and failures stay as they were
        out[f"samp_{g}"] = d[f"samp_{g}"].astype(np.float64).copy()
        out[f"inl_{g}"] = d[f"inl_{g}"].copy()
        out[f"kind_{g}"] = d[f"kind_{g}"].copy()
        out[f"rho_{g}"] = np.full(n, np.nan)
        out[f"rho_se_{g}"] = np.full(n, np.nan)
        out[f"scale_{g}"] = np.full(n, np.nan)
    starts = np.r_[0, np.flatnonzero(np.diff(fr)) + 1, n]
    rows_of = {int(fr[a]): np.arange(a, b) for a, b in zip(starts[:-1], starts[1:])}
    stats = {g: [0, 0] for g in GAPS}  # pairs with E, pairs where E failed
    for f, r1 in rows_of.items():
        for g in GAPS:
            r2 = rows_of.get(f + g)
            if r2 is None:
                continue
            _, i1, i2 = np.intersect1d(tid[r1], tid[r2], return_indices=True)
            if len(i1) < 15:
                continue
            a, b = r1[i1], r2[i2]
            p1, p2 = xy[a], xy[b]
            if np.median(np.linalg.norm(p2 - p1, axis=1)) < STATIONARY_PX:
                continue  # homography pair, kept from the cache
            res = estimate_E(p1, p2, K)
            if res is None:
                stats[g][1] += 1
                continue
            E, F, inl = res
            stats[g][0] += 1
            out[f"samp_{g}"][a] = G.sampson(F, p1, p2)
            out[f"inl_{g}"][a] = inl
            out[f"kind_{g}"][a] = 1
            try:
                _, R, t, _ = cv2.recoverPose(E, p1[inl], p2[inl], K)
                r_u, se_u = G.inverse_depth_from_motion(K, R, t.ravel(), p1, p2)
                zc = z[a]
                ok = inl & np.isfinite(zc) & (zc < 40)
                if ok.sum() > 20:
                    s = np.median(r_u[ok] * zc[ok])
                    if s > 0:
                        out[f"rho_{g}"][a], out[f"rho_se_{g}"][a], out[f"scale_{g}"][a] = r_u, se_u, s
            except cv2.error:
                pass
    os.makedirs(out_dir(tracker), exist_ok=True)
    np.savez_compressed(os.path.join(out_dir(tracker), f"seq{seq:04d}.npz"),
                        **{k: (v.astype(np.float32) if v.dtype == np.float64 else v) for k, v in out.items()})
    return seq, n, stats, time.time() - t0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seqs", default=",".join(str(s) for s in range(21)))
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--tracker", choices=["klt", "cotracker"], default="klt")
    a = ap.parse_args()
    seqs = sorted((int(s) for s in a.seqs.split(",")), key=lambda s: -kitti.n_frames(s))
    with Pool(a.workers) as pool:
        for seq, n, stats, dt in pool.imap_unordered(partial(process, tracker=a.tracker), seqs):
            print(f"seq {seq:04d}: {n} rows, E pairs ok/failed {stats}, {dt:.0f}s", flush=True)


if __name__ == "__main__":
    main()
