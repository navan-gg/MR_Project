"""Ground-truth labels for tracked points on KITTI tracking.

Object speed: world positions of each track (via OXTS poses) fitted with a line over +-3 frames.
Point label at frame t:
  1  moving  : inside a labelled object whose speed > V_MOVING and whose 3D box contains the point
  0  static  : everything else that we are confident about
 -1  ignore  : DontCare regions, objects with ambiguous speed, or points in a moving object's
               2D box without a valid stereo depth to decide object vs background
"""
import warnings

import cv2
import numpy as np

V_STATIC = 0.5    # m/s, below: static
V_MOVING = 0.75   # m/s, above: moving; in between: ignored
LEAD_TYPES = ("Car", "Van", "Truck")


def stereo_matcher():
    bs = 5
    return cv2.StereoSGBM_create(minDisparity=0, numDisparities=128, blockSize=bs,
                                 P1=8 * bs * bs, P2=32 * bs * bs, disp12MaxDiff=1,
                                 uniquenessRatio=10, speckleWindowSize=100, speckleRange=2,
                                 mode=cv2.STEREO_SGBM_MODE_SGBM_3WAY)


def disparity(matcher, left, right):
    return matcher.compute(left, right).astype(np.float32) / 16.0


def sample_depth(disp, pts, fx, baseline):
    """Median disparity in a 3x3 window -> depth (m); NaN where invalid."""
    h, w = disp.shape
    x = np.clip(np.round(pts[:, 0]).astype(int), 1, w - 2)
    y = np.clip(np.round(pts[:, 1]).astype(int), 1, h - 2)
    win = np.stack([disp[y + dy, x + dx] for dy in (-1, 0, 1) for dx in (-1, 0, 1)], axis=1)
    win = np.where(win > 0.5, win, np.nan)
    d = np.nanmedian(win, axis=1) if win.size else np.zeros(0)
    valid = np.sum(np.isfinite(win), axis=1) >= 5
    z = np.where(valid & (d > 0.5), fx * baseline / np.where(d > 0, d, 1), np.nan)
    return z


def disparity_stats(disp, pts, r=2):
    """Reliability of the disparity around each point, over a (2r+1)^2 window:
    robust spread (1.4826 * MAD of the valid disparities, px) and the number of valid pixels.
    SGBM fails in patches (low texture, depth edges, thin structures), which shows up as
    spread or holes in the window."""
    h, w = disp.shape
    x = np.clip(np.round(pts[:, 0]).astype(int), r, w - r - 1)
    y = np.clip(np.round(pts[:, 1]).astype(int), r, h - r - 1)
    win = np.stack([disp[y + dy, x + dx] for dy in range(-r, r + 1) for dx in range(-r, r + 1)], axis=1)
    win = np.where(win > 0.5, win, np.nan)
    n_valid = np.sum(np.isfinite(win), axis=1)
    if not len(win):
        return np.zeros(0), n_valid
    with warnings.catch_warnings():  # all-NaN windows give NaN spread, which is what we want
        warnings.simplefilter("ignore", RuntimeWarning)
        med = np.nanmedian(win, axis=1)
        spread = 1.4826 * np.nanmedian(np.abs(win - med[:, None]), axis=1)
    return spread, n_valid


def object_speeds(labels, T_w_c, n_frames):
    """{(frame, track_id): world velocity (3,)} using a line fit over +-3 frames."""
    tracks = {}
    for f, objs in labels.items():
        for o in objs:
            if o.track_id < 0:
                continue
            c = o.loc.copy()
            c[1] -= o.dims[0] / 2.0
            tracks.setdefault(o.track_id, {})[f] = (T_w_c[f] @ np.r_[c, 1.0])[:3]
    vel = {}
    for tid, d in tracks.items():
        fr = sorted(d)
        for f in fr:
            w = [g for g in fr if abs(g - f) <= 3]
            if len(w) < 4:
                continue
            P = np.array([d[g] for g in w])
            t = np.array(w, float) / 10.0
            A = np.c_[t - t.mean(), np.ones(len(t))]
            vel[(f, tid)] = np.linalg.lstsq(A, P, rcond=None)[0][0]
    return vel


def _inside_box(X0, o, margin):
    """X0: (n,3) points in rectified cam-0 coords. Per-point 'inside o's 3D box (+margin)'."""
    h, w, l = o.dims
    c = o.loc - np.array([0, h / 2.0, 0])
    cr, sr = np.cos(o.ry), np.sin(o.ry)
    R = np.array([[cr, 0, sr], [0, 1, 0], [-sr, 0, cr]])
    p = (X0 - c) @ R    # into object frame (R^T (X - c))
    return (np.abs(p[:, 0]) <= l / 2 + margin) & (np.abs(p[:, 1]) <= h / 2 + margin) & \
           (np.abs(p[:, 2]) <= w / 2 + margin)


def label_points(pts, z, objs, vel, frame, calib, ego_vel_w, T_w_c):
    """Per-point label, object track id, lead flag and speed ratio v_o/v_c for the object."""
    n = len(pts)
    lab = np.zeros(n, np.int8)
    obj_id = np.full(n, -1, np.int32)
    lead = np.zeros(n, bool)
    ratio = np.full(n, np.nan)
    if n == 0:
        return lab, obj_id, lead, ratio
    K = calib.K
    t2 = np.linalg.inv(K) @ calib.P2[:, 3]
    fx = K[0, 0]
    zz = np.where(np.isfinite(z), z, 1.0)
    X2 = np.c_[(pts[:, 0] - K[0, 2]) * zz / fx, (pts[:, 1] - K[1, 2]) * zz / K[1, 1], zz]
    X0 = X2 - t2
    has_z = np.isfinite(z)
    vc = np.linalg.norm(ego_vel_w[:2])
    ego_dir = ego_vel_w[:2] / vc if vc > 1e-3 else None

    for o in objs or []:
        x1, y1, x2, y2 = o.bbox
        in2d = (pts[:, 0] >= x1) & (pts[:, 0] <= x2) & (pts[:, 1] >= y1) & (pts[:, 1] <= y2)
        if not in2d.any():
            continue
        if o.type == "DontCare":
            lab[in2d] = -1
            continue
        v = vel.get((frame, o.track_id))
        speed = None if v is None else float(np.linalg.norm(v[:2]))
        if speed is None or V_STATIC <= speed <= V_MOVING:
            state = -1
        else:
            state = 1 if speed > V_MOVING else 0
        # stereo depth error grows with Z^2; allow a generous margin along the box
        margin = 0.5 + 2.0 * zz ** 2 * 0.5 / (fx * calib.baseline)
        inside = in2d & has_z & _inside_box(X0, o, margin)
        undecided = in2d & ~has_z
        if state == 1:
            lab[inside] = 1
            lab[undecided & (lab != 1)] = -1
        elif state == -1:
            lab[(inside | undecided) & (lab != 1)] = -1
        # state 0: points stay static (0) unless set by another object
        obj_id[inside] = o.track_id
        if state == 1 and o.type in LEAD_TYPES:
            heading_fwd = -np.sin(o.ry)  # cos of angle between object heading and camera +Z
            if abs(o.loc[0]) < 2.0 and 0 < o.loc[2] < 40 and heading_fwd > np.cos(np.deg2rad(20)):
                lead[inside] = True
                if ego_dir is not None and vc > 1.0:
                    ratio[inside] = float(v[:2] @ ego_dir) / vc
    return lab, obj_id, lead, ratio

