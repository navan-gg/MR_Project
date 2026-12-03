"""Ground-truth labels for tracked points from the Velodyne scans instead of SGBM stereo.

The stereo labels (labels.label_points) put each tracked point in 3D with SGBM depth and test it
against the labelled 3D boxes. Our depth test also uses SGBM, so the two can share errors. Here
the 3D position comes from the LiDAR, which is what the KITTI boxes were annotated on:
  1. every LiDAR point in front of the camera is projected into image_02 and given a state:
     1 inside the box of a moving object, -1 inside the box of an object with ambiguous speed
     or no speed, 0 otherwise (static boxes and background);
  2. a tracked point takes the LiDAR points projected within R_PX px (at most K_NB);
     moving if at least half of them are moving, static if none is moving or ambiguous,
     ignored otherwise (mixed: object borders, where the point may be on either side);
  3. without LiDAR support (LiDAR covers only the lower ~2/3 of the image) a point inside a
     moving or ambiguous object's 2D box is ignored and any other point stays static, as in the
     stereo labels. DontCare boxes are ignored.
Speeds, thresholds and the lead-vehicle rule are the same as in labels.py.
"""
import os

import numpy as np
from scipy.spatial import cKDTree

import kitti
from labels import LEAD_TYPES, V_MOVING, V_STATIC, _inside_box

R_PX = 5.0       # px; vertical spacing of the 64 beams is about 4-6 px in the near field
K_NB = 8
BOX_MARGIN = 0.2  # m around the 3D box (LiDAR is accurate; the boxes are a little loose)
GROUND_CUT = 0.15  # m; LiDAR points less than this above the box bottom are road, not object


def load_velodyne(seq, frame):
    p = os.path.join(kitti.DATA_ROOT, "training", "velodyne", f"{seq:04d}", f"{frame:06d}.bin")
    return np.fromfile(p, np.float32).reshape(-1, 4)[:, :3]


def project(scan, calib, shape):
    """LiDAR -> rectified camera-0 3D points X0 and image_02 pixels uv, for points in view."""
    X0 = (calib.R_rect @ calib.T_velo_cam @ np.c_[scan, np.ones(len(scan))].T).T[:, :3]
    X0 = X0[X0[:, 2] > 1.0]
    uvw = (calib.P2 @ np.c_[X0, np.ones(len(X0))].T).T
    uv = uvw[:, :2] / uvw[:, 2:3]
    h, w = shape
    ok = (uv[:, 0] >= 0) & (uv[:, 0] < w) & (uv[:, 1] >= 0) & (uv[:, 1] < h)
    return X0[ok], uv[ok]


def object_state(o, vel, frame):
    v = vel.get((frame, o.track_id))
    speed = None if v is None else float(np.linalg.norm(v[:2]))
    if speed is None or V_STATIC <= speed <= V_MOVING:
        return -1, v
    return (1 if speed > V_MOVING else 0), v


def label_points_lidar(pts, scan, objs, vel, frame, calib, ego_vel_w, shape):
    """Same outputs as labels.label_points plus the LiDAR depth of each point (NaN if none)."""
    n = len(pts)
    lab = np.zeros(n, np.int8)
    obj_id = np.full(n, -1, np.int32)
    lead = np.zeros(n, bool)
    ratio = np.full(n, np.nan)
    zl = np.full(n, np.nan)
    if n == 0:
        return lab, obj_id, lead, ratio, zl
    X0, uv = project(scan, calib, shape)
    oid = np.full(len(X0), -1, np.int32)
    vc = np.linalg.norm(ego_vel_w[:2])
    ego_dir = ego_vel_w[:2] / vc if vc > 1e-3 else None
    info = {}
    dontcare = dontcare_mask(pts, objs)
    objs = [o for o in objs or [] if o.type != "DontCare"]
    mov_any, amb_any = np.zeros(len(X0), bool), np.zeros(len(X0), bool)
    for o in objs:
        s, v = object_state(o, vel, frame)
        # the margin must not reach the road under the object: LiDAR sees plenty of it
        inside = _inside_box(X0, o, BOX_MARGIN) & (X0[:, 1] < o.loc[1] - GROUND_CUT)
        mov_any |= inside & (s == 1)
        amb_any |= inside & (s == -1)
        oid[inside] = o.track_id
        info[o.track_id] = (o, s, v)
    st = np.where(mov_any, 1, np.where(amb_any, -1, 0)).astype(np.int8)

    # neighbours of each tracked point among the projected LiDAR points
    if len(uv):
        d, nb = cKDTree(uv).query(pts, k=K_NB, distance_upper_bound=R_PX)
        has = np.isfinite(d)
        nbc = np.where(has, nb, 0)
        cnt = has.sum(1)
        mov = (has & (st[nbc] == 1)).sum(1)
        amb = (has & (st[nbc] == -1)).sum(1)
        support = cnt > 0
        with np.errstate(invalid="ignore"):
            zz = np.where(has, X0[nbc, 2], np.nan)
            zl = np.nanmedian(np.where(cnt[:, None] > 0, zz, 0.0), axis=1)
        zl[~support] = np.nan
    else:
        support = np.zeros(n, bool)
        cnt = mov = amb = np.zeros(n, int)
        nbc, has = np.zeros((n, K_NB), int), np.zeros((n, K_NB), bool)
    is_mov = support & (2 * mov >= cnt)
    mixed = support & ~is_mov & ((mov > 0) | (amb > 0))
    lab[is_mov] = 1
    lab[mixed] = -1
    # object id = most common object among the point's moving LiDAR neighbours
    for i in np.flatnonzero(support):
        ids = oid[nbc[i][has[i]]]
        ids = ids[ids >= 0]
        if len(ids):
            u, c = np.unique(ids, return_counts=True)
            obj_id[i] = u[np.argmax(c)]

    # no LiDAR support: decide from the 2D boxes as in the stereo labels
    for o in objs:
        _, s, _ = info[o.track_id]
        x1, y1, x2, y2 = o.bbox
        in2d = (pts[:, 0] >= x1) & (pts[:, 0] <= x2) & (pts[:, 1] >= y1) & (pts[:, 1] <= y2)
        if s != 0:
            lab[in2d & ~support & (lab != 1)] = -1
    lab[dontcare & (lab != 1)] = -1

    for i in np.flatnonzero(lab == 1):
        if obj_id[i] < 0:
            continue
        o, s, v = info[obj_id[i]]
        heading_fwd = -np.sin(o.ry)
        if o.type in LEAD_TYPES and abs(o.loc[0]) < 2.0 and 0 < o.loc[2] < 40 \
                and heading_fwd > np.cos(np.deg2rad(20)):
            lead[i] = True
            if ego_dir is not None and vc > 1.0:
                ratio[i] = float(v[:2] @ ego_dir) / vc
    return lab, obj_id, lead, ratio, zl


def dontcare_mask(pts, objs):
    m = np.zeros(len(pts), bool)
    for o in objs or []:
        if o.type == "DontCare":
            x1, y1, x2, y2 = o.bbox
            m |= (pts[:, 0] >= x1) & (pts[:, 0] <= x2) & (pts[:, 1] >= y1) & (pts[:, 1] <= y2)
    return m
