#!/usr/bin/env python3
"""Run tracking, two-view geometry, stereo depth and ground-truth labelling on KITTI
tracking sequences and cache one table of tracked points per sequence.

Usage: python scripts/process_sequence.py [--seqs 0,1,...] [--workers 10]
Output: $CACHE/seqXXXX.npz with one row per (frame, tracked point).
"""
import argparse
import os
import sys
import time
from multiprocessing import Pool

import cv2
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
import geometry as G  # noqa: E402
import kitti  # noqa: E402
import labels as L  # noqa: E402
from tracking import Tracker  # noqa: E402

CACHE = os.environ.get("MR_CACHE", "/media/navanshu/crucial/MR_project/cache")
GAPS = (1, 2, 4)


def process(seq):
    cv2.setNumThreads(1)
    t0 = time.time()
    calib = kitti.load_calib(seq)
    K = calib.K
    t2 = np.linalg.inv(K) @ calib.P2[:, 3]
    T_w_c = kitti.camera_poses(seq, calib)
    labs = kitti.load_labels(seq)
    n = kitti.n_frames(seq)
    vel = L.object_speeds(labs, T_w_c, n)
    ox = kitti.load_oxts(seq)
    # ego velocity in world coords from consecutive poses (central difference)
    pos = T_w_c[:, :3, 3]
    ego_vel = np.gradient(pos, axis=0) * kitti.FPS
    stereo = L.stereo_matcher()

    tracker = Tracker()
    frames = []
    for f in range(n):
        ids, pts = tracker.step(kitti.load_image(seq, f, 2))
        frames.append((ids, pts))

    rows = {k: [] for k in ["frame", "tid", "x", "y", "z", "label", "obj", "lead", "ratio",
                            "ego_speed"]}
    for g in GAPS:
        for k in ["samp", "kind", "inl", "samp_orc", "rho", "rho_se", "scale"]:
            rows[f"{k}_{g}"] = []
    pair_info = []

    for f in range(n):
        ids, pts = frames[f]
        m = len(ids)
        disp = L.disparity(stereo, kitti.load_image(seq, f, 2), kitti.load_image(seq, f, 3))
        z = L.sample_depth(disp, pts, K[0, 0], calib.baseline)
        lab, obj, lead, ratio = L.label_points(pts, z, labs.get(f, []), vel, f, calib,
                                               ego_vel[f], T_w_c)
        rows["frame"].append(np.full(m, f, np.int32))
        rows["tid"].append(ids.astype(np.int64))
        rows["x"].append(pts[:, 0])
        rows["y"].append(pts[:, 1])
        rows["z"].append(z)
        rows["label"].append(lab)
        rows["obj"].append(obj)
        rows["lead"].append(lead)
        rows["ratio"].append(ratio)
        rows["ego_speed"].append(np.full(m, np.hypot(ox[f, 8], ox[f, 9])))

        for g in GAPS:
            samp = np.full(m, np.nan)
            kind = np.zeros(m, np.int8)
            inl = np.zeros(m, bool)
            samp_orc = np.full(m, np.nan)
            rho = np.full(m, np.nan)
            rho_se = np.full(m, np.nan)
            scale = np.full(m, np.nan)
            if f + g < n:
                ids2, pts2 = frames[f + g]
                common, i1, i2 = np.intersect1d(ids, ids2, return_indices=True)
                p1, p2 = pts[i1].astype(np.float64), pts2[i2].astype(np.float64)
                est = G.estimate_motion(p1, p2)
                Fo, Ro, to = G.oracle_F(K, T_w_c[f], T_w_c[f + g], t2)
                samp_orc[i1] = G.sampson(Fo, p1, p2)
                if est["kind"] is not None:
                    samp[i1] = est["residual"]
                    kind[i1] = 1 if est["kind"] == "F" else 2
                    inl[i1] = est["inliers"]
                if est["kind"] == "F":
                    try:
                        R, t = G.pose_from_F(est["model"], K, p1, p2, est["inliers"])
                        r_u, se_u = G.inverse_depth_from_motion(K, R, t, p1, p2)
                        zc = z[i1]
                        ok = est["inliers"] & np.isfinite(zc) & (zc < 40)
                        if ok.sum() > 20:
                            s = np.median(r_u[ok] * zc[ok])
                            if s > 0:
                                rho[i1], rho_se[i1], scale[i1] = r_u, se_u, s
                    except cv2.error:
                        pass
                pair_info.append((f, g, len(common), est["median_flow"],
                                  {None: 0, "F": 1, "H": 2}[est["kind"]],
                                  float(np.linalg.norm(to))))
            rows[f"samp_{g}"].append(samp)
            rows[f"kind_{g}"].append(kind)
            rows[f"inl_{g}"].append(inl)
            rows[f"samp_orc_{g}"].append(samp_orc)
            rows[f"rho_{g}"].append(rho)
            rows[f"rho_se_{g}"].append(rho_se)
            rows[f"scale_{g}"].append(scale)

    out = {k: np.concatenate(v) for k, v in rows.items()}
    out["pairs"] = np.array([p for p in pair_info], dtype=float)
    out["fx"] = K[0, 0]
    out["baseline"] = calib.baseline
    os.makedirs(CACHE, exist_ok=True)
    np.savez_compressed(os.path.join(CACHE, f"seq{seq:04d}.npz"), **out)
    return seq, n, len(out["frame"]), time.time() - t0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seqs", default=",".join(str(s) for s in range(21)))
    ap.add_argument("--workers", type=int, default=10)
    args = ap.parse_args()
    seqs = [int(s) for s in args.seqs.split(",")]
    # longest sequences first so the pool finishes evenly
    seqs.sort(key=lambda s: -kitti.n_frames(s))
    with Pool(args.workers) as pool:
        for seq, n, rows, dt in pool.imap_unordered(process, seqs):
            print(f"seq {seq:04d}: {n} frames, {rows} point-rows, {dt:.0f}s", flush=True)


if __name__ == "__main__":
    main()
