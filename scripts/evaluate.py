#!/usr/bin/env python3
"""Evaluate the epipolar baseline and our extensions on the cached KITTI tables.

Tuning set: sequences 0-9 (choose thresholds), test set: 10-20 (report).
Writes figures and LaTeX-ready numbers to results/ (KLT tracks, the default) or to
results/cotracker/ with --tracker cotracker (CoTracker3 tracks, same pipeline otherwise).
--labels lidar uses the LiDAR ground truth (scripts/lidar_labels.py) instead of the stereo one
and writes to results/lidar/ (and results/lidar/cotracker/).
"""
import argparse
import json
import os
import sys
import warnings

import numpy as np  # noqa: E402
from scipy.sparse import coo_matrix  # noqa: E402
from scipy.sparse.csgraph import connected_components  # noqa: E402
from scipy.spatial import cKDTree  # noqa: E402

CACHE = os.environ.get("MR_CACHE", "/media/navanshu/crucial/MR_project/cache")
CACHE_CT = os.environ.get("MR_CACHE_CT", CACHE + "_cotracker")
OUT = os.environ.get("MR_RESULTS", os.path.join(os.path.dirname(__file__), "..", "results"))


LABELS = "stereo"
DEPTH = "stereo"    # depth used by the depth test; "lidar" (--depth lidar) is a diagnostic
MODEL = "F"         # two-view model; "essential" (--model essential) reads <cache>_essential
KUNDU = False       # --kundu: add the Kundu et al. (IROS 2009) baseline from <cache>_kundu
TRIFOCAL = False    # --trifocal: add the three-view transfer test from <cache>_trifocal
DIAG = False        # failure_cases.py: also return stereo and LiDAR depth per point
HISTORY = ()        # learned inputs over the last N frames of the track (scripts/history.py)


def use_tracker(tracker, labels="stereo"):
    """Point CACHE and OUT at the tables of one tracker ('klt' or 'cotracker') and choose the
    ground truth ('stereo': SGBM-based, as in the mid-term report; 'lidar': Velodyne-based)."""
    global CACHE, OUT, LABELS
    LABELS = labels
    base = os.environ.get("MR_RESULTS", os.path.join(os.path.dirname(__file__), "..", "results"))
    if labels == "lidar":
        base = os.path.join(base, "lidar")
    CACHE, OUT = (CACHE_CT, os.path.join(base, "cotracker")) if tracker == "cotracker" else \
        (os.environ.get("MR_CACHE", "/media/navanshu/crucial/MR_project/cache"), base)
TUNE = list(range(0, 10))
TEST = list(range(10, 21))
SIGMA_PX = 0.5      # assumed tracking noise (px) for the inverse-depth test
SIGMA_D = 0.5       # assumed stereo disparity noise (px)
MISMATCH_PX2 = 4.0  # static point with oracle Sampson > 4 px^2 (2 px) = wrong correspondence
ORACLE_OK = 0.05    # ... but only in frames where the OXTS-based F fits static points (median px^2)
TAUS = np.logspace(-2, 2.3, 44)
KAPPAS = [2, 3, 4, 6, 8, 12, 16]
GROUP_R = 30.0      # px, neighbourhood for spatial grouping
GROUP_FLOW = 2.0    # px, max flow difference between linked tracks
GROUP_MIN = 3       # smallest group that counts as a moving object
STEREO_MIN_VALID = 20  # of 25 pixels in the 5x5 disparity window, else no usable depth
PERSIST_K = 4       # depth test over the last 4 frame pairs (t-3..t, each with gap 4)
VOTE_FRAC = 0.5     # object vote: a segment is moving if at least half its points are flagged


def features(seq, extra=False):
    d = np.load(os.path.join(CACHE, f"seq{seq:04d}.npz"))
    order = np.lexsort((d["frame"], d["tid"]))
    c = {k: d[k][order] for k in d.files if d[k].ndim == 1 and len(d[k]) == len(order)}
    if MODEL == "essential":  # scripts/essential.py: same rows, E instead of F
        de = np.load(os.path.join(CACHE.rstrip("/\\") + "_essential", f"seq{seq:04d}.npz"))
        c.update({k: de[k][order].astype(c[k].dtype) for k in de.files})
    n = len(order)
    tid, fr = c["tid"], c["frame"]
    if LABELS == "lidar":
        for k in ("label", "obj", "lead", "ratio"):
            c[k] = c[k + "_lidar"]
    if DEPTH == "lidar":
        lidar_depth(c)

    def shift(a, k, fill=np.nan):
        out = np.full(n, fill, dtype=float)
        out[:n - k] = a[k:]
        return out

    same = {k: np.r_[(tid[k:] == tid[:-k]) & (fr[k:] == fr[:-k] + k), np.zeros(k, bool)]
            for k in (1, 2, 3, 4)}
    s1 = np.stack([c["samp_1"]] + [np.where(same[k], shift(c["samp_1"], k), np.nan)
                                    for k in (1, 2, 3)], axis=1)
    valid = same[4] & np.all(np.isfinite(s1), axis=1) & (c["label"] != -1)
    fx, b = float(d["fx"]), float(d["baseline"])
    sig_s = SIGMA_D / (fx * b)
    f = {}
    for g in (1, 2, 4):
        rho, se, sc, z = c[f"rho_{g}"], c[f"rho_se_{g}"], c[f"scale_{g}"], c["z"]
        zs = (rho / sc - 1.0 / z) / np.sqrt((se * SIGMA_PX / sc) ** 2 + sig_s ** 2)
        f[f"z{g}"] = np.where(np.isfinite(zs), np.abs(zs), 0.0)

    # Robust depth test (gap 4): the stereo noise of each point grows with the spread of the
    # disparities around it, and depth is dropped where the disparity window has holes. SGBM
    # fails in patches (plain road, depth edges, thin poles), which is what both of these catch.
    # (Also tried on 0-9 and rejected: inflating the tracking noise by the point's Sampson
    # residual, and per-frame median/MAD re-scaling; both suppressed the lead vehicle.)
    rho, se, sc, z = c["rho_4"], c["rho_se_4"], c["scale_4"], c["z"]
    sig_d = np.sqrt(SIGMA_D ** 2 + np.nan_to_num(c["dspread"], nan=np.inf) ** 2) / (fx * b)
    if DEPTH == "lidar":  # same nominal noise floor as stereo, without the disparity spread:
        sig_d = np.full(n, SIGMA_D / (fx * b))  # the motion side dominates (static MAD ~0.003 1/m)
    zr = (rho / sc - 1.0 / z) / np.sqrt((se * SIGMA_PX / sc) ** 2 + sig_d ** 2)
    zr[c["dvalid"] < STEREO_MIN_VALID] = np.nan
    zr = np.abs(zr)
    f["z4r"] = np.where(np.isfinite(zr), zr, 0.0)
    # depth persistence: 40% quantile of the robust score over frames t-3..t of the same track
    # (3 of 4 pairs must agree, as for the epipolar test; fewer pairs at the start of a track)
    back = [zr] + [np.where(same[k][np.r_[np.zeros(k, int), np.arange(n - k)]] & (np.arange(n) >= k),
                            np.r_[np.full(k, np.nan), zr[:n - k]], np.nan)
                   for k in range(1, PERSIST_K)]
    with warnings.catch_warnings():  # tracks with no usable depth give NaN, kept as "no flag"
        warnings.simplefilter("ignore", RuntimeWarning)
        zp = np.nanquantile(np.stack(back, axis=1), 0.4, axis=1, method="lower")
    f["z4p"] = np.where(np.isfinite(zp), zp, 0.0)
    srt = np.sort(s1, axis=1)
    if TRIFOCAL:  # scripts/trifocal.py: transfer error into view t+4 (px^2), NaN = no transfer
        f["tri2"] = np.load(os.path.join(CACHE.rstrip("/\\") + "_trifocal", f"seq{seq:04d}.npz"))["tri_2"][order]
    if KUNDU:  # scripts/kundu.py: epipolar (OXTS F) + flow-vector bound, both in px^2
        dk = np.load(os.path.join(CACHE.rstrip("/\\") + "_kundu", f"seq{seq:04d}.npz"))
        k1 = np.fmax(c["samp_orc_1"], dk["fvb_1"][order])
        f["kundu1"] = k1
        f["kundu4"] = np.fmax(c["samp_orc_4"], dk["fvb_4"][order])
        ks = np.stack([k1] + [np.where(same[k], shift(k1, k), np.nan) for k in (1, 2, 3)], axis=1)
        f["kpers5"] = np.sort(np.nan_to_num(ks, nan=0.0), axis=1)[:, 1]
    # the OXTS-based F is only trusted in frames where it explains the static scene well
    st = (c["label"] == 0) & np.isfinite(c["samp_orc_1"])
    med = np.full(int(fr.max()) + 1, np.inf)
    for f_ in np.unique(fr[st]):
        med[f_] = np.median(c["samp_orc_1"][st & (fr == f_)])
    orc_ok = med[fr] < ORACLE_OK
    out = dict(
        seq=np.full(n, seq), frame=fr, x=c["x"], y=c["y"],
        fx_=shift(c["x"], 1) - c["x"], fy_=shift(c["y"], 1) - c["y"],
        label=c["label"], lead=c["lead"], ratio=c["ratio"], ego=c["ego_speed"], obj=c["obj"],
        idep=np.where(c["dvalid"] >= STEREO_MIN_VALID, 1.0 / c["z"], np.nan), sig_d=sig_d,
        base1=c["samp_1"], base2=c["samp_2"], base4=c["samp_4"], orc1=c["samp_orc_1"],
        pers3=np.min(s1[:, :2], axis=1), pers5=srt[:, 1],
        mism=(c["label"] == 0) & (c["samp_orc_1"] > MISMATCH_PX2) & orc_ok,
        mism_valid=orc_ok,
        **f,
    )
    if DIAG:
        out.update(z=c["z"], dvalid=c["dvalid"], zl=c.get("z_lidar", np.full(n, np.nan)))
    if extra:
        out.update(ml_inputs(c, n, same, shift, s1, f, zr, rho / sc - 1.0 / z, fx, b))
    return {k: np.asarray(v)[valid] for k, v in out.items()}


def lidar_depth(c):
    """Diagnostic (to_do item 5): replace the SGBM depth with the LiDAR depth z_lidar. The metric
    scale of the motion inverse depth is re-estimated per frame pair from LiDAR in the same way
    (median of rho * Z over F inliers with Z < 40 m). Points without LiDAR support get no depth
    (dvalid 0), points with support count as fully valid with no disparity spread."""
    zl = c["z_lidar"].astype(float)
    ok = np.isfinite(zl)
    c["z"] = np.where(ok, zl, np.nan)
    c["dvalid"] = np.where(ok, 25, 0)
    c["dspread"] = np.where(ok, 0.0, np.nan)
    fr = c["frame"]
    for g in (1, 2, 4):
        rho, inl = c[f"rho_{g}"], c[f"inl_{g}"].astype(bool)
        sc = np.full(len(fr), np.nan)
        use = inl & ok & (zl < 40) & np.isfinite(rho)
        for f_ in np.unique(fr[np.isfinite(rho)]):
            sel = fr == f_
            u = use & sel
            if u.sum() > 20:
                s_ = np.median(rho[u] * zl[u])
                if s_ > 0:
                    sc[sel] = s_
        c[f"scale_{g}"] = sc


def ml_inputs(c, n, same, shift, s1, f, zr, dz, fx, b):
    """Per-point inputs of the learned classifier (scripts/learned.py), prefixed g_ (geometric
    scores) or m_ (motion and appearance only, no geometric model). Only frames t-4..t+4 of the
    track are used, the same window as the persistence test. NaN means 'not available'."""
    tid, fr = c["tid"], c["frame"]
    prev_ok = {k: np.r_[np.zeros(k, bool), same[k][:n - k]] for k in (1, 2, 3, 4)}

    def prev(a, k):
        return np.where(prev_ok[k], np.r_[np.full(k, np.nan), a[:n - k]], np.nan)

    lg = lambda a: np.log10(np.asarray(a, float) + 1e-4)  # noqa: E731
    fxv, fyv = shift(c["x"], 1) - c["x"], shift(c["y"], 1) - c["y"]
    _, first, inv = np.unique(tid, return_index=True, return_inverse=True)
    g = {}
    for k in range(4):
        g[f"g_samp1_t{k}"] = lg(s1[:, k])
    for k in (1, 2, 3, 4):
        g[f"g_samp1_tm{k}"] = lg(prev(c["samp_1"], k))
    g["g_samp2"], g["g_samp4"] = lg(c["samp_2"]), lg(c["samp_4"])
    g["g_pers5"] = lg(np.sort(s1, axis=1)[:, 1])
    for k in ("z1", "z2", "z4", "z4r", "z4p"):
        g[f"g_{k}"] = f[k]
    g["g_zr_signed"] = np.where(c["dvalid"] >= STEREO_MIN_VALID, dz * fx * b, np.nan)  # px of disparity
    g["g_inlier"] = c["inl_1"].astype(float)
    # frame context: how well the estimated F explains this frame
    uf, finv = np.unique(fr, return_inverse=True)
    med = np.array([np.nanmedian(c["samp_1"][finv == i]) if np.isfinite(c["samp_1"][finv == i]).any()
                    else np.nan for i in range(len(uf))])
    g["g_frame_samp"] = lg(med[finv])
    m = {}
    m["m_x"], m["m_y"] = c["x"], c["y"]
    m["m_fx"], m["m_fy"] = fxv, fyv
    for k in (1, 2, 3):
        m[f"m_fx_tm{k}"], m[f"m_fy_tm{k}"] = prev(fxv, k), prev(fyv, k)
        m[f"m_fx_t{k}"] = np.where(same[k + 1], shift(fxv, k), np.nan)
        m[f"m_fy_t{k}"] = np.where(same[k + 1], shift(fyv, k), np.nan)
    m["m_idep"] = np.where(c["dvalid"] >= STEREO_MIN_VALID, 1.0 / c["z"], np.nan)
    m["m_dspread"], m["m_dvalid"] = c["dspread"], c["dvalid"].astype(float)
    m["m_ego"] = c["ego_speed"]
    m["m_age"] = (fr - fr[first][inv]).astype(float)
    if HISTORY:
        h = track_history(tid, {"samp1": lg(c["samp_1"]), "z4r": f["z4r"], "fx": fxv, "fy": fyv,
                                "idep": m["m_idep"]}, HISTORY)
        g.update({k: v for k, v in h.items() if k.startswith("g_")})
        m.update({k: v for k, v in h.items() if k.startswith("m_")})
    return {**g, **m}


def track_history(tid, x, windows):
    """Causal summaries of a track over its last N frames (rows sorted by track, then frame):
    mean and max of the Sampson distance (log) and of the robust depth score (geometric, g_), and
    mean, standard deviation and mean absolute change of the flow and the stereo inverse depth
    (m_). NaNs are skipped. Only for to_do item 2 (does a longer track history help?)."""
    n = len(tid)
    new_track = np.r_[True, tid[1:] != tid[:-1]]
    start = np.maximum.accumulate(np.where(new_track, np.arange(n), 0))  # first row of the track
    pos = np.arange(n) - start                                           # rows since track start

    def rolling(v, N):
        """mean, std and max of v over the last N rows of the same track (NaN-aware)."""
        ok = np.isfinite(v)
        v0 = np.where(ok, v, 0.0)
        cs = np.r_[0, np.cumsum(v0)]
        cs2 = np.r_[0, np.cumsum(v0 * v0)]
        cn = np.r_[0, np.cumsum(ok)]
        lo = np.maximum(start, np.arange(n) - N + 1)
        hi = np.arange(n) + 1
        cnt = cn[hi] - cn[lo]
        with np.errstate(invalid="ignore", divide="ignore"):
            mean = (cs[hi] - cs[lo]) / cnt
            var = (cs2[hi] - cs2[lo]) / cnt - mean ** 2
        mx = np.where(ok, v, -np.inf)
        for k in range(1, N):
            prev = np.full(n, -np.inf)
            prev[k:] = np.where(ok[:n - k], v[:n - k], -np.inf)
            mx = np.maximum(mx, np.where(pos >= k, prev, -np.inf))
        mx[~np.isfinite(mx)] = np.nan
        return mean, np.sqrt(np.maximum(var, 0.0)), mx

    out = {}
    for N in windows:
        for k, v in x.items():
            v = np.asarray(v, float)
            mean, std, mx = rolling(v, N)
            if k in ("samp1", "z4r"):
                out[f"g_h{N}_{k}_mean"], out[f"g_h{N}_{k}_max"] = mean, mx
            else:
                out[f"m_h{N}_{k}_mean"], out[f"m_h{N}_{k}_std"] = mean, std
                dv = np.abs(np.r_[np.nan, np.diff(v)])
                dv[new_track] = np.nan
                out[f"m_h{N}_{k}_dmean"] = rolling(dv, N)[0]
        out[f"m_h{N}_len"] = np.minimum(pos + 1, N).astype(float)
    return out


def load(seqs):
    parts = [features(s) for s in seqs]
    return {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}


def frame_groups(D):
    key = D["seq"].astype(np.int64) * 100000 + D["frame"]
    order = np.argsort(key, kind="stable")
    bounds = np.flatnonzero(np.diff(key[order])) + 1
    return np.split(order, bounds)


def group_filter(D, cand, groups):
    """Keep candidates that belong to a spatially coherent group with similar flow."""
    keep = np.zeros(len(cand), bool)
    for idx in groups:
        ci = idx[cand[idx]]
        if len(ci) < GROUP_MIN:
            continue
        P = np.c_[D["x"][ci], D["y"][ci]]
        pairs = cKDTree(P).query_pairs(GROUP_R, output_type="ndarray")
        if len(pairs):
            dfl = np.hypot(D["fx_"][ci[pairs[:, 0]]] - D["fx_"][ci[pairs[:, 1]]],
                           D["fy_"][ci[pairs[:, 0]]] - D["fy_"][ci[pairs[:, 1]]])
            pairs = pairs[dfl < GROUP_FLOW]
        m = len(ci)
        if len(pairs) == 0:
            continue
        A = coo_matrix((np.ones(len(pairs)), (pairs[:, 0], pairs[:, 1])), shape=(m, m))
        _, comp = connected_components(A, directed=False)
        sizes = np.bincount(comp)
        keep[ci[sizes[comp] >= GROUP_MIN]] = True
    return keep


def segments(D, groups):
    """Split each frame's points into object-like segments, independent of any threshold.
    Two points are linked when they are within GROUP_R px, their flow differs by less than
    GROUP_FLOW px and their stereo inverse depths agree within 3 sigma (points without usable
    depth are not linked). Returns a segment id per point, -1 for segments under GROUP_MIN."""
    seg = np.full(len(D["label"]), -1, np.int64)
    nxt = 0
    for idx in groups:
        ok = idx[np.isfinite(D["idep"][idx])]
        if len(ok) < GROUP_MIN:
            continue
        pairs = cKDTree(np.c_[D["x"][ok], D["y"][ok]]).query_pairs(GROUP_R, output_type="ndarray")
        if not len(pairs):
            continue
        a, b = ok[pairs[:, 0]], ok[pairs[:, 1]]
        keep = ((np.hypot(D["fx_"][a] - D["fx_"][b], D["fy_"][a] - D["fy_"][b]) < GROUP_FLOW)
                & (np.abs(D["idep"][a] - D["idep"][b])
                   < 3 * np.hypot(D["sig_d"][a], D["sig_d"][b])))
        pairs = pairs[keep]
        m = len(ok)
        A = coo_matrix((np.ones(len(pairs)), (pairs[:, 0], pairs[:, 1])), shape=(m, m))
        _, comp = connected_components(A, directed=False)
        sizes = np.bincount(comp)
        big = sizes[comp] >= GROUP_MIN
        _, local = np.unique(comp[big], return_inverse=True)
        seg[ok[big]] = nxt + local
        nxt += int(local.max()) + 1 if big.any() else 0
    return seg


def object_vote(D, cand, mode):
    """Decide per segment instead of per point: a segment is moving when at least VOTE_FRAC of
    its points are flagged. 'add' only adds the rest of such segments; 'majority' also clears
    flags in segments that fail the vote. Points outside any segment keep their own decision."""
    seg = D["seg"]
    ok = seg >= 0
    frac = (np.bincount(seg[ok], weights=cand[ok].astype(float), minlength=seg.max() + 1)
            / np.maximum(np.bincount(seg[ok], minlength=seg.max() + 1), 1))
    flag = frac >= VOTE_FRAC
    out = cand.copy()
    out[ok] = (cand[ok] | flag[seg[ok]]) if mode == "add" else flag[seg[ok]]
    return out


def prf(pred, gt):
    tp = np.sum(pred & gt)
    fp = np.sum(pred & ~gt)
    fn = np.sum(~pred & gt)
    p = tp / max(tp + fp, 1)
    r = tp / max(tp + fn, 1)
    return p, r, 2 * p * r / max(p + r, 1e-12)


METHODS = {
    # name: (epipolar score key or None, grouping, depth score key or None, object vote or None)
    "Epipolar (2 frames)": ("base1", False, None, None),
    "Epipolar, gap 2": ("base2", False, None, None),
    "Epipolar, gap 4": ("base4", False, None, None),
    "Persistence (3 frames)": ("pers3", False, None, None),
    "Persistence (5 frames)": ("pers5", False, None, None),
    "Persistence (5) + grouping": ("pers5", True, None, None),
    "Depth test only (gap 4) + grouping": (None, True, "z4", None),
    "Pers. (5) + grouping + depth": ("pers5", True, "z4", None),
    "F from OXTS poses (2 frames)": ("orc1", False, None, None),
    # after the mid-term: robust noise model, depth persistence, object-level vote
    "Robust depth only + grouping": (None, True, "z4r", None),
    "Robust depth, persistent + grouping": (None, True, "z4p", None),
    "Pers. + grouping + robust depth": ("pers5", True, "z4r", None),
    "Pers. + grouping + robust persistent depth": ("pers5", True, "z4p", None),
    "Robust persistent depth + grouping + object vote": (None, True, "z4p", "add"),
    "Pers. + grouping + robust persistent depth + object vote": ("pers5", True, "z4p", "add"),
}


KUNDU_METHODS = {  # only with --kundu
    "Kundu: epipolar + FVB (OXTS, 2 frames)": ("kundu1", False, None, None),
    "Kundu: epipolar + FVB (OXTS, gap 4)": ("kundu4", False, None, None),
    "Kundu: persistence (5) + grouping": ("kpers5", True, None, None),
}


QUICK = ["Epipolar (2 frames)", "Epipolar, gap 4", "Persistence (5) + grouping",
         "Robust persistent depth + grouping + object vote",
         "Pers. + grouping + robust persistent depth + object vote"]  # --quick keeps these + added methods


TRIFOCAL_METHODS = {  # only with --trifocal
    "Trifocal transfer (t, t+2, t+4)": ("tri2", False, None, None),
    "Trifocal transfer + grouping": ("tri2", True, None, None),
    "Trifocal + grouping + robust persistent depth + object vote": ("tri2", True, "z4p", "add"),
}


def predict(D, groups, method, tau, kappa=None):
    key, grp, dkey, vote = METHODS[method]
    cand = (np.nan_to_num(D[key], nan=0.0) > tau) if key else np.zeros(len(D["label"]), bool)
    if dkey is not None:
        cand |= D[dkey] > kappa
    if grp:
        cand = group_filter(D, cand, groups)
    if vote:
        cand = object_vote(D, cand, vote)
    return cand


def sweep(D, groups, method, kappa=None):
    gt = D["label"] == 1
    if METHODS[method][0] is None:  # no epipolar score: tau has no effect
        return np.tile(prf(predict(D, groups, method, TAUS[0], kappa), gt), (len(TAUS), 1))
    return np.array([prf(predict(D, groups, method, t, kappa), gt) for t in TAUS])


def ap(curve):
    p, r = curve[:, 0], curve[:, 1]
    o = np.argsort(r)
    r, p = np.r_[0, r[o]], np.r_[p[o][0], p[o]]
    p = np.maximum.accumulate(p[::-1])[::-1]
    return float(np.sum(np.diff(r) * p[1:]))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--tracker", choices=["klt", "cotracker"], default="klt")
    parser.add_argument("--labels", choices=["stereo", "lidar"], default="stereo")
    parser.add_argument("--depth", choices=["stereo", "lidar"], default="stereo",
                        help="depth for the depth test; lidar writes to <out>/depth_lidar")
    parser.add_argument("--trifocal", action="store_true",
                        help="add the trifocal transfer test (scripts/trifocal.py); writes to <out>/trifocal")
    parser.add_argument("--kundu", action="store_true",
                        help="add the Kundu et al. baseline (scripts/kundu.py); writes to <out>/kundu")
    parser.add_argument("--model", choices=["F", "essential"], default="F",
                        help="essential: 5-point E from scripts/essential.py; writes to <out>/essential")
    parser.add_argument("--quick", action="store_true",
                        help="only the QUICK baseline methods plus any added ones; no figures")
    a = parser.parse_args()
    use_tracker(a.tracker, a.labels)
    parser_model = a.model
    global DEPTH, OUT, MODEL, KUNDU, TRIFOCAL
    KUNDU, TRIFOCAL = a.kundu, a.trifocal
    if TRIFOCAL:
        OUT = os.path.join(OUT, "trifocal")
        METHODS.update(TRIFOCAL_METHODS)
    if KUNDU:
        OUT = os.path.join(OUT, "kundu")
        METHODS.update(KUNDU_METHODS)
    if a.quick:
        added = set(TRIFOCAL_METHODS if TRIFOCAL else ()) | set(KUNDU_METHODS if KUNDU else ())
        for m in list(METHODS):
            if m not in QUICK and m not in added:
                del METHODS[m]
    DEPTH, MODEL = a.depth, parser_model
    if MODEL == "essential":
        OUT = os.path.join(OUT, "essential")
    if DEPTH == "lidar":
        OUT = os.path.join(OUT, "depth_lidar")
    os.makedirs(OUT, exist_ok=True)
    print("loading", flush=True)
    Dt, Ds = load(TUNE), load(TEST)
    Gt, Gs = frame_groups(Dt), frame_groups(Ds)
    Dt["seg"], Ds["seg"] = segments(Dt, Gt), segments(Ds, Gs)
    res = {"n_tune": int(len(Dt["label"])), "n_test": int(len(Ds["label"])),
           "moving_frac_test": float(np.mean(Ds["label"] == 1)),
           "lead_points_test": int(Ds["lead"].sum())}

    # tune tau (and kappa) on 0-9 for best F1
    chosen = {}
    for m in METHODS:
        if METHODS[m][2] is None:
            c = sweep(Dt, Gt, m)
            i = int(np.argmax(c[:, 2]))
            chosen[m] = (float(TAUS[i]), None)
        else:
            best = (-1, None, None)
            for k in KAPPAS:
                c = sweep(Dt, Gt, m, k)
                i = int(np.argmax(c[:, 2]))
                if c[i, 2] > best[0]:
                    best = (c[i, 2], float(TAUS[i]), k)
            chosen[m] = (best[1], best[2])
        print(m, "chosen", chosen[m], flush=True)
    res["chosen"] = chosen

    # test-set curves and operating points
    gt = Ds["label"] == 1
    curves, table = {}, {}
    for m in METHODS:
        tau, k = chosen[m]
        curves[m] = sweep(Ds, Gs, m, k)
        pred = predict(Ds, Gs, m, tau, k)
        p, r, f1 = prf(pred, gt)
        mm = Ds["mism"]
        stv = (Ds["label"] == 0) & Ds["mism_valid"] & ~mm
        table[m] = dict(P=p, R=r, F1=f1, AP=ap(curves[m]) if METHODS[m][0] else float("nan"),
                        tau=tau, kappa=k,
                        mism_flagged=float(np.mean(pred[mm])) if mm.any() else float("nan"),
                        static_flagged=float(np.mean(pred[stv])),
                        fp_from_mism=float(np.sum(pred & mm) / max(np.sum(pred & ~gt & Ds["mism_valid"]), 1)))
        print(m, {kk: round(v, 3) if isinstance(v, float) else v for kk, v in table[m].items()},
              flush=True)
    res["table"] = table
    res["n_mismatch_test"] = int(Ds["mism"].sum())
    res["mism_valid_frac_test"] = float(np.mean(Ds["mism_valid"]))
    st = Ds["label"] == 0
    res["static_resid_median"] = {"estimated": float(np.nanmedian(Ds["base1"][st])),
                                  "oxts": float(np.nanmedian(Ds["orc1"][st]))}

    # ego-speed bins
    bins = [(0, 1), (1, 5), (5, 10), (10, 100)]
    speed = {}
    for m in ["Epipolar (2 frames)", "Persistence (5) + grouping", "Pers. (5) + grouping + depth",
              "Pers. + grouping + robust persistent depth",
              "Pers. + grouping + robust persistent depth + object vote"]:
        if m not in METHODS:
            continue
        tau, k = chosen[m]
        pred = predict(Ds, Gs, m, tau, k)
        speed[m] = []
        for lo, hi in bins:
            sel = (Ds["ego"] >= lo) & (Ds["ego"] < hi)
            p, r, f1 = prf(pred[sel], gt[sel])
            speed[m].append(dict(lo=lo, hi=hi, P=p, R=r, n=int(sel.sum()), n_mov=int(gt[sel].sum())))
    res["speed"] = speed

    # lead vehicle: point recall per v_o/v_c bin and object-frame detection
    rb = [(-10, 0.5), (0.5, 0.9), (0.9, 1.1), (1.1, 10)]
    lead = {}
    L = Ds["lead"]
    for m in METHODS:
        tau, k = chosen[m]
        pred = predict(Ds, Gs, m, tau, k)
        lead[m] = []
        for lo, hi in rb:
            sel = L & (Ds["ratio"] >= lo) & (Ds["ratio"] < hi)
            key = (Ds["seq"][sel].astype(np.int64) * 10**9 + Ds["frame"][sel].astype(np.int64) * 10**4
                   + Ds["obj"][sel].astype(np.int64))
            _, inv = np.unique(key, return_inverse=True)
            n_obj = int(inv.max() + 1) if len(inv) else 0
            frac = (np.bincount(inv, weights=pred[sel].astype(float), minlength=n_obj)
                    / np.maximum(np.bincount(inv, minlength=n_obj), 1)) if n_obj else np.zeros(0)
            lead[m].append(dict(lo=lo, hi=hi, R=float(np.mean(pred[sel])) if sel.any() else float("nan"),
                                n=int(sel.sum()), n_obj=n_obj,
                                obj_det=float(np.mean(frac >= 0.25)) if n_obj else float("nan")))
    res["lead"] = lead
    # whole-frame precision in frames with a lead vehicle
    json.dump(res, open(os.path.join(OUT, "results.json"), "w"), indent=1, default=float)
    np.savez(os.path.join(OUT, "pr_curves.npz"), taus=TAUS, **{m: c for m, c in curves.items()})

    # figures
    if a.quick:
        print("done", flush=True)
        return
    import make_figures
    make_figures.main(OUT)
    print("done", flush=True)


if __name__ == "__main__":
    main()
