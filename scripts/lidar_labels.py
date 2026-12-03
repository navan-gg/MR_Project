#!/usr/bin/env python3
"""Add LiDAR-based ground truth to cached point tables (see src/lidar_labels.py).

Adds label_lidar, obj_lidar, lead_lidar, ratio_lidar and z_lidar (LiDAR depth, m) to every
$CACHE/seqXXXX.npz; the stereo labels stay as they are. Run after process_sequence.py.

Usage: python scripts/lidar_labels.py [--tracker klt|cotracker] [--seqs 0,1,...] [--workers 10]
"""
import argparse
import os
import sys
import time
from functools import partial
from multiprocessing import Pool

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
import kitti  # noqa: E402
import labels as L  # noqa: E402
import lidar_labels as LL  # noqa: E402

CACHE = os.environ.get("MR_CACHE", "/media/navanshu/crucial/MR_project/cache")
CACHE_CT = os.environ.get("MR_CACHE_CT", CACHE + "_cotracker")
SHAPE = (375, 1242)  # fallback; the real size is read from the first image


def run(seq, cache):
    t0 = time.time()
    path = os.path.join(cache, f"seq{seq:04d}.npz")
    d = dict(np.load(path))
    calib = kitti.load_calib(seq)
    T_w_c = kitti.camera_poses(seq, calib)
    labs = kitti.load_labels(seq)
    n = kitti.n_frames(seq)
    vel = L.object_speeds(labs, T_w_c, n)
    ego_vel = np.gradient(T_w_c[:, :3, 3], axis=0) * kitti.FPS
    shape = kitti.load_image(seq, 0, 2).shape
    m = len(d["frame"])
    out = dict(label_lidar=np.zeros(m, np.int8), obj_lidar=np.full(m, -1, np.int32),
               lead_lidar=np.zeros(m, bool), ratio_lidar=np.full(m, np.nan),
               z_lidar=np.full(m, np.nan, np.float32))
    order = np.argsort(d["frame"], kind="stable")
    bounds = np.searchsorted(d["frame"][order], np.arange(n + 1))
    for f in range(n):
        idx = order[bounds[f]:bounds[f + 1]]
        if not len(idx):
            continue
        pts = np.c_[d["x"][idx], d["y"][idx]].astype(np.float64)
        try:
            scan = LL.load_velodyne(seq, f)
        except FileNotFoundError:  # 4 frames of seq 1 (177-180) have no scan in KITTI: ignore them
            out["label_lidar"][idx] = -1
            continue
        lab, obj, lead, ratio, zl = LL.label_points_lidar(
            pts, scan, labs.get(f, []), vel, f, calib, ego_vel[f], shape)
        out["label_lidar"][idx], out["obj_lidar"][idx] = lab, obj
        out["lead_lidar"][idx], out["ratio_lidar"][idx], out["z_lidar"][idx] = lead, ratio, zl
    d.update(out)
    np.savez_compressed(path + ".tmp.npz", **d)
    os.replace(path + ".tmp.npz", path)
    st, sl = d["label"], out["label_lidar"]
    both = (st != -1) & (sl != -1)
    return (seq, time.time() - t0, float(np.mean(sl == 1)), float(np.mean(sl == -1)),
            float(np.mean(st[both] == sl[both])) if both.any() else float("nan"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tracker", choices=["klt", "cotracker"], default="klt")
    ap.add_argument("--seqs", default=",".join(str(s) for s in range(21)))
    ap.add_argument("--workers", type=int, default=10)
    args = ap.parse_args()
    cache = CACHE_CT if args.tracker == "cotracker" else CACHE
    seqs = sorted((int(s) for s in args.seqs.split(",")), key=lambda s: -kitti.n_frames(s))
    with Pool(args.workers) as pool:
        for seq, dt, mov, ign, agree in pool.imap_unordered(partial(run, cache=cache), seqs):
            print(f"seq {seq:04d}: {dt:.0f}s  moving {mov:.3f}  ignored {ign:.3f}  "
                  f"agrees with stereo labels {agree:.3f}", flush=True)


if __name__ == "__main__":
    main()
