#!/usr/bin/env python3
"""Three-view (trifocal) transfer test on KITTI with estimated cameras (to_do item 11).

The mid-term simulation (synthetic.py) showed that transferring a lead-vehicle point into a third
view only gives an error above the noise level when the relative speed changes (braking,
accelerating) and even then only ~1.6 px at 8 m/s^2. This script measures it on real data:

compute: for every frame t and gap g (default 2, frames t, t+g, t+2g, as in the simulation):
  1. estimate the cameras from the tracks themselves (K known): E between views 1 and 2 (RANSAC,
     1 px, the static majority), pose from E, triangulation of the inliers, then view 3 by
     resection (PnP + RANSAC) against those 3D points: three cameras with one consistent scale;
  2. triangulate every point seen in all three views from views 1 and 2 as if it were static,
     project it into view 3: transfer error (px^2). The error is stored on the row of frame t.
  Writes <MR_CACHE>_trifocal/seqXXXX.npz (tri_g, row order of the cache) and `evaluate.py
  --trifocal` adds the methods.

analyse (--analyse): splits frames into steady driving, braking/accelerating (|a_long| > 1 m/s^2
from OXTS) and turning (|yaw rate| > 5 deg/s), and reports the transfer error of static, moving
and lead points per segment type and speed ratio, and how often each gets above the static 95%
quantile. Writes <MR_RESULTS>/trifocal.json.

  python scripts/trifocal.py --workers 8
  python scripts/trifocal.py --analyse
"""
import argparse
import json
import os
import sys
import time
from functools import partial
from multiprocessing import Pool

import cv2
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
import kitti  # noqa: E402

CACHE = os.environ.get("MR_CACHE", "/media/navanshu/crucial/MR_project/cache")
OUT = os.environ.get("MR_RESULTS", os.path.join(os.path.dirname(__file__), "..", "results"))
GAP = 2
STATIONARY_PX = 0.5
ACC_LONG = 1.0     # m/s^2, braking / accelerating
YAW_RATE = 5.0     # deg/s, turning
MIN_PAR_DEG = 0.1  # rays closer than this (no parallax) give no transfer


def out_dir():
    return CACHE.rstrip("/\\") + "_trifocal"


def triangulate(P1, P2, p1, p2):
    X = cv2.triangulatePoints(P1, P2, p1.T, p2.T)
    return (X[:3] / X[3]).T


def three_view(K, p1, p2, p3):
    """Transfer error (px^2) of each point into view 3, or None if the cameras fail."""
    if np.median(np.linalg.norm(p2 - p1, axis=1)) < STATIONARY_PX:
        return None
    try:
        E, m = cv2.findEssentialMat(p1, p2, K, cv2.RANSAC, 0.999, 1.0, maxIters=5000)
    except cv2.error:
        return None
    if E is None or E.shape[0] < 3:
        return None
    E = E[:3]
    inl = m.ravel().astype(bool)
    try:
        _, R, t, mp = cv2.recoverPose(E, p1[inl], p2[inl], K)
    except cv2.error:
        return None
    P1 = K @ np.c_[np.eye(3), np.zeros(3)]
    P2 = K @ np.c_[R, t]
    X = triangulate(P1, P2, p1, p2)
    # rays with enough parallax, in front of both cameras
    r1 = (np.c_[p1, np.ones(len(p1))] @ np.linalg.inv(K).T)
    r2 = (np.c_[p2, np.ones(len(p2))] @ np.linalg.inv(K).T) @ R  # in camera-1 coordinates
    cosang = np.sum(r1 * r2, 1) / np.linalg.norm(r1, axis=1) / np.linalg.norm(r2, axis=1)
    par = np.degrees(np.arccos(np.clip(cosang, -1, 1)))
    front = (X[:, 2] > 0) & ((X @ R.T + t.ravel())[:, 2] > 0)
    good = front & (par > MIN_PAR_DEG)
    use = inl & good
    if use.sum() < 12:
        return None
    try:
        ok, rv, tv, pin = cv2.solvePnPRansac(X[use], p3[use], K, None, reprojectionError=2.0,
                                             iterationsCount=500, flags=cv2.SOLVEPNP_EPNP)
    except cv2.error:
        return None
    if not ok or pin is None or len(pin) < 12:
        return None
    sel = np.flatnonzero(use)[pin.ravel()]
    rv, tv = cv2.solvePnPRefineLM(X[sel], p3[sel], K, None, rv, tv)
    q, _ = cv2.projectPoints(X, rv, tv, K, None)
    err = np.sum((q.reshape(-1, 2) - p3) ** 2, axis=1)
    err[~good] = np.nan
    return err


def process(seq, gap=GAP):
    cv2.setNumThreads(1)
    t0 = time.time()
    d = np.load(os.path.join(CACHE, f"seq{seq:04d}.npz"))
    K = kitti.load_calib(seq).K
    fr, tid = d["frame"], d["tid"]
    xy = np.c_[d["x"], d["y"]].astype(np.float64)
    n = len(fr)
    tri = np.full(n, np.nan, np.float32)
    starts = np.r_[0, np.flatnonzero(np.diff(fr)) + 1, n]
    rows_of = {int(fr[a]): np.arange(a, b) for a, b in zip(starts[:-1], starts[1:])}
    done = 0
    for f, r1 in rows_of.items():
        r2, r3 = rows_of.get(f + gap), rows_of.get(f + 2 * gap)
        if r2 is None or r3 is None:
            continue
        common = np.intersect1d(np.intersect1d(tid[r1], tid[r2]), tid[r3])
        if len(common) < 30:
            continue
        i1 = r1[np.isin(tid[r1], common)]
        i2 = r2[np.isin(tid[r2], common)]
        i3 = r3[np.isin(tid[r3], common)]
        i1, i2, i3 = (i[np.argsort(tid[i])] for i in (i1, i2, i3))
        err = three_view(K, xy[i1], xy[i2], xy[i3])
        if err is not None:
            tri[i1] = err
            done += 1
    os.makedirs(out_dir(), exist_ok=True)
    np.savez_compressed(os.path.join(out_dir(), f"seq{seq:04d}.npz"), **{f"tri_{gap}": tri})
    return seq, len(rows_of), done, time.time() - t0


def segments(seq):
    """Per frame: 0 steady, 1 braking/accelerating, 2 turning (turning wins)."""
    ox = kitti.load_oxts(seq)
    a_long = ox[:, 14]            # ax: forward acceleration (OXTS index 14), m/s^2
    yaw = np.degrees(ox[:, 19])   # wz: yaw rate (OXTS index 19), rad/s
    seg = np.zeros(len(ox), int)
    seg[np.abs(a_long) > ACC_LONG] = 1
    seg[np.abs(yaw) > YAW_RATE] = 2
    return seg


def analyse(gap=GAP):
    names = {0: "steady", 1: "braking/accel", 2: "turning"}
    rows = {k: {"static": [], "moving": [], "lead": [], "lead_ratio": [], "seq": []} for k in names}
    for seq in range(21):
        d = np.load(os.path.join(CACHE, f"seq{seq:04d}.npz"))
        tr = np.load(os.path.join(out_dir(), f"seq{seq:04d}.npz"))[f"tri_{gap}"]
        seg = segments(seq)[d["frame"]]
        lab, lead, ratio = d["label_lidar"], d["lead_lidar"], d["ratio_lidar"]
        ok = np.isfinite(tr)
        for k in names:
            m = ok & (seg == k)
            rows[k]["static"].append(tr[m & (lab == 0)])
            rows[k]["moving"].append(tr[m & (lab == 1) & ~lead])
            rows[k]["lead"].append(tr[m & lead])
            rows[k]["lead_ratio"].append(ratio[m & lead])
            rows[k]["seq"].append(np.full(int((m & lead).sum()), seq))
    all_static = np.concatenate([np.concatenate(rows[k]["static"]) for k in names])
    q95 = float(np.percentile(all_static, 95))
    res = dict(gap=gap, static_q95_px2=q95, segment_rule=f"|a_long| > {ACC_LONG} m/s^2 braking/accel, "
               f"|yaw rate| > {YAW_RATE} deg/s turning (turning wins)", segments={})
    for k, nm in names.items():
        r = {kk: np.concatenate(v) for kk, v in rows[k].items()}
        out = {}
        for kind in ("static", "moving", "lead"):
            e = r[kind]
            out[kind] = dict(n=int(len(e)), median_px=float(np.sqrt(np.median(e))) if len(e) else float("nan"),
                             above_static_q95=float(np.mean(e > q95)) if len(e) else float("nan"))
        lr = []
        for lo, hi in [(-10, 0.5), (0.5, 0.9), (0.9, 1.1), (1.1, 10)]:
            m = (r["lead_ratio"] >= lo) & (r["lead_ratio"] < hi)
            lr.append(dict(lo=lo, hi=hi, n=int(m.sum()),
                           median_px=float(np.sqrt(np.median(r["lead"][m]))) if m.any() else float("nan"),
                           above_static_q95=float(np.mean(r["lead"][m] > q95)) if m.any() else float("nan")))
        out["lead_by_ratio"] = lr
        out["lead_sequences"] = sorted(set(int(s) for s in r["seq"]))
        res["segments"][nm] = out
        print(nm, {kk: (vv["n"], round(vv["median_px"], 2), round(vv["above_static_q95"], 3))
                   for kk, vv in out.items() if kk in ("static", "moving", "lead")}, flush=True)
    os.makedirs(OUT, exist_ok=True)
    json.dump(res, open(os.path.join(OUT, "trifocal.json"), "w"), indent=1, default=float)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seqs", default=",".join(str(s) for s in range(21)))
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--gap", type=int, default=GAP)
    ap.add_argument("--analyse", action="store_true")
    a = ap.parse_args()
    if a.analyse:
        analyse(a.gap)
        return
    seqs = sorted((int(s) for s in a.seqs.split(",")), key=lambda s: -kitti.n_frames(s))
    with Pool(a.workers) as pool:
        for seq, nf, done, dt in pool.imap_unordered(partial(process, gap=a.gap), seqs):
            print(f"seq {seq:04d}: {done}/{nf} frames with three cameras, {dt:.0f}s", flush=True)


if __name__ == "__main__":
    main()
