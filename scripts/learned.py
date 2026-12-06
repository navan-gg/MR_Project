#!/usr/bin/env python3
"""Learned moving-point classifier on KLT and CoTracker3 tracks, compared with the geometric
pipeline on the same tracks.

For each point (frame t, track) a gradient-boosted tree classifier predicts moving vs static
from a window of the track (frames t-4..t+4, the window the persistence test already uses):
  - "learned, no geometry": image position, flow history, stereo inverse depth, ego speed,
    track age and the same quantities relative to the point's image neighbours. No F, no
    Sampson distance, no depth-from-motion: what a learned model gets without our geometry.
  - "learned + geometry": the above plus the geometric scores (Sampson distances over gaps and
    over the track, the depth-test z-scores, frame-level fit of F) and their neighbourhood.
Training uses sequences 0-9 only. The decision threshold is chosen on 0-9 from out-of-fold
predictions (5 folds, split by sequence), then a final model is fitted on all of 0-9. Numbers are
on 10-20. The geometric methods use the tau/kappa that evaluate.py chose on 0-9 for each tracker,
so run `evaluate.py` and `evaluate.py --tracker cotracker` first.

Object-level numbers use one denominator for both trackers: every (sequence, frame, object) with
at least one moving point in either tracker's evaluated set. An object a tracker has no points on
counts as missed.

Writes results/learned.json and results/learned_{pr,lead}.pdf (results/lidar/... with
--labels lidar).
"""
import argparse
import gc
import json
import os
import sys
import time
import warnings

import numpy as np
from scipy.spatial import cKDTree
from sklearn.ensemble import HistGradientBoostingClassifier

sys.path.insert(0, os.path.dirname(__file__))
import evaluate as E  # noqa: E402

OUT = os.environ.get("MR_RESULTS", os.path.join(os.path.dirname(__file__), "..", "results"))
TRACKERS = ["klt", "cotracker"]
NAMES = {"klt": "KLT", "cotracker": "CoTracker3"}
GEO = ["Epipolar (2 frames)", "Persistence (5) + grouping",
       "Pers. + grouping + robust persistent depth + object vote"]
K_NB = 8          # image neighbours for the context inputs
FOLDS = 5
HGB = dict(max_iter=300, learning_rate=0.1, max_leaf_nodes=63, min_samples_leaf=200,
           l2_regularization=1.0, early_stopping=False, random_state=0)
OBJ_FRAC = 0.25   # an object is detected in a frame when >= 25% of its points are flagged
DROP = set()      # input names left out (--no-position drops the image position m_x, m_y)
SUFFIX = ""       # output file suffix, "_nopos" with --no-position


def context(D, groups):
    """Neighbourhood inputs: for each point, the median over its K_NB nearest image neighbours
    in the same frame, and the point's difference from it."""
    n = len(D["label"])
    names = {"g_pers5": "g", "g_z4p": "g", "g_samp1_t0": "g",
             "m_fx": "m", "m_fy": "m", "m_idep": "m", "m_fx_t3": "m", "m_fy_t3": "m"}
    out = {f"{p}_nb_{k}": np.full(n, np.nan) for k, p in names.items()}
    out.update({f"{p}_d_{k}": np.full(n, np.nan) for k, p in names.items()})
    for idx in groups:
        if len(idx) < 2:
            continue
        k = min(K_NB + 1, len(idx))
        _, nb = cKDTree(np.c_[D["x"][idx], D["y"][idx]]).query(np.c_[D["x"][idx], D["y"][idx]], k)
        nb = idx[nb[:, 1:]]
        for key, p in names.items():
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)
                med = np.nanmedian(D[key][nb], axis=1)
            out[f"{p}_nb_{key}"][idx] = med
            out[f"{p}_d_{key}"][idx] = D[key][idx] - med
    return out


def load(seqs):
    parts = [E.features(s, extra=True) for s in seqs]
    D = {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}
    del parts
    for k in D:  # classifier inputs in float32 to fit in memory
        if k[:2] in ("g_", "m_"):
            D[k] = D[k].astype(np.float32)
    G = E.frame_groups(D)
    D.update({k: v.astype(np.float32) for k, v in context(D, G).items()})
    D["seg"] = E.segments(D, G)
    return D, G


def inputs(D, with_geometry):
    keys = sorted(k for k in D if (k.startswith("m_") or (with_geometry and k.startswith("g_")))
                  and k not in DROP)
    return np.stack([D[k] for k in keys], axis=1).astype(np.float32), keys


def best_threshold(p, y):
    o = np.argsort(-p)
    tp = np.cumsum(y[o])
    prec, rec = tp / np.arange(1, len(o) + 1), tp / max(y.sum(), 1)
    f1 = 2 * prec * rec / np.maximum(prec + rec, 1e-12)
    i = int(np.argmax(f1))
    return float(p[o][i]), float(f1[i])


def pr_curve(p, y, n=200):
    """Precision/recall at n score quantiles and average precision (step interpolation)."""
    o = np.argsort(-p)
    tp = np.cumsum(y[o])
    prec, rec = tp / np.arange(1, len(o) + 1), tp / max(y.sum(), 1)
    ap = float(np.sum(np.diff(np.r_[0, rec]) * np.maximum.accumulate(prec[::-1])[::-1]))
    i = np.unique(np.linspace(0, len(o) - 1, n).astype(int))
    return np.c_[prec[i], rec[i]], ap


def fit_and_predict(Dt, Ds, with_geometry):
    Xt, keys = inputs(Dt, with_geometry)
    Xs, _ = inputs(Ds, with_geometry)
    yt = (Dt["label"] == 1).astype(int)
    oof = np.zeros(len(yt))
    seqs = np.unique(Dt["seq"])
    for k in range(FOLDS):
        held = np.isin(Dt["seq"], seqs[k::FOLDS])
        clf = HistGradientBoostingClassifier(**HGB).fit(Xt[~held], yt[~held])
        oof[held] = clf.predict_proba(Xt[held])[:, 1]
    thr, f1_oof = best_threshold(oof, yt)
    clf = HistGradientBoostingClassifier(**HGB).fit(Xt, yt)
    return clf.predict_proba(Xs)[:, 1], thr, f1_oof, oof, keys


def obj_keys(D, sel):
    return (D["seq"][sel].astype(np.int64) * 10**9 + D["frame"][sel].astype(np.int64) * 10**4
            + D["obj"][sel].astype(np.int64))


def object_detection(D, pred, sel, universe):
    """Fraction of the object-frames in `universe` detected (>= OBJ_FRAC of the tracker's
    points on it flagged); objects without points in this tracker count as missed."""
    if not len(universe):
        return float("nan")
    key = obj_keys(D, sel)
    u, inv = np.unique(key, return_inverse=True)
    frac = np.bincount(inv, weights=pred[sel].astype(float)) / np.bincount(inv)
    det = set(u[frac >= OBJ_FRAC].tolist())
    return float(np.mean([k in det for k in universe.tolist()]))


RB = [(-10, 0.5), (0.5, 0.9), (0.9, 1.1), (1.1, 10)]


def static_object_rates(D, pred):
    """Flag rate on points of labelled objects that are static (parked or stopped cars), overall
    and in seq 16 (the stopped car ahead). A position prior would flag these."""
    so = (D["label"] == 0) & (D["obj"] >= 0)
    s16 = so & (D["seq"] == 16)
    return dict(static_obj_flagged=float(np.mean(pred[so])) if so.any() else float("nan"),
                seq16_static_obj_flagged=float(np.mean(pred[s16])) if s16.any() else float("nan"))


def lead_sel(D, lo, hi):
    return D["lead"] & (D["ratio"] >= lo) & (D["ratio"] < hi)


def score(D, pred, uni, prob=None):
    gt = D["label"] == 1
    p, r, f1 = E.prf(pred, gt)
    stv = (D["label"] == 0) & D["mism_valid"] & ~D["mism"]
    row = dict(P=p, R=r, F1=f1, static_flagged=float(np.mean(pred[stv])),
               **({} if not SUFFIX else static_object_rates(D, pred)),
               mism_flagged=float(np.mean(pred[D["mism"]])) if D["mism"].any() else float("nan"),
               obj_det=object_detection(D, pred, gt & (D["obj"] >= 0), uni["moving"]))
    if prob is not None:
        row["AP"] = pr_curve(prob, gt)[1]
    row["lead"] = [dict(lo=lo, hi=hi, R=float(np.mean(pred[lead_sel(D, lo, hi)]))
                        if lead_sel(D, lo, hi).any() else float("nan"),
                        n=int(lead_sel(D, lo, hi).sum()),
                        obj_det=object_detection(D, pred, lead_sel(D, lo, hi), uni["lead"][i]))
                   for i, (lo, hi) in enumerate(RB)]
    return row


def tracker_stats(tracker, labels):
    """Points per frame and track lengths over all 21 sequences (before any filtering)."""
    E.use_tracker(tracker, labels)
    ppf, lens, static_res = [], [], []
    for s in range(21):
        d = np.load(os.path.join(E.CACHE, f"seq{s:04d}.npz"))
        ppf.append(np.bincount(d["frame"]))
        lens.append(np.unique(d["tid"], return_counts=True)[1])
        st = d["label_lidar" if labels == "lidar" else "label"] == 0
        static_res.append(d["samp_1"][st & np.isfinite(d["samp_1"])])
    ppf, lens, static_res = np.concatenate(ppf), np.concatenate(lens), np.concatenate(static_res)
    # length a typical point belongs to (weighted by points, not by tracks)
    return dict(points_per_frame=float(ppf.mean()), track_len_mean=float(lens.mean()),
                point_track_len_median=float(np.median(np.repeat(lens, lens))),
                frac_points_on_tracks_ge20=float(np.sum(lens[lens >= 20]) / lens.sum()),
                static_sampson_median=float(np.median(static_res)))


def main():
    global OUT, SUFFIX
    ap = argparse.ArgumentParser()
    ap.add_argument("--labels", choices=["stereo", "lidar"], default="stereo")
    ap.add_argument("--no-position", action="store_true",
                    help="leave out the image position (m_x, m_y); writes learned_nopos.*")
    a = ap.parse_args()
    labels = a.labels
    if a.no_position:
        DROP.update({"m_x", "m_y"})
        SUFFIX = "_nopos"
    if labels == "lidar":
        OUT = os.path.join(OUT, "lidar")
    t0 = time.time()
    res = {"trackers": {}}
    # one tracker at a time (both at once does not fit in 16 GB); keep only what scoring needs
    SLIM = ["seq", "frame", "obj", "label", "lead", "ratio", "mism", "mism_valid"]
    kept, curves = {}, {}
    for tr in TRACKERS:
        E.use_tracker(tr, labels)
        chosen = json.load(open(os.path.join(E.OUT, "results.json")))["chosen"]
        Dt, Gt = load(E.TUNE)
        Ds, Gs = load(E.TEST)
        print(tr, "loaded", len(Dt["label"]), len(Ds["label"]), f"{time.time() - t0:.0f}s", flush=True)
        gt = Ds["label"] == 1
        preds, info = {}, {}
        for m in GEO:
            tau, k = chosen[m]
            preds[m] = (E.predict(Ds, Gs, m, tau, k), None)
            info[m] = dict(tau=tau, kappa=k)
            curves[f"{tr}|{m}"] = np.load(os.path.join(E.OUT, "pr_curves.npz"))[m][:, :2]
        for name, wg in [("Learned, no geometry", False), ("Learned + geometry", True)]:
            prob, thr, f1_oof, oof, keys = fit_and_predict(Dt, Ds, wg)
            pred = prob >= thr
            preds[name] = (pred, prob)
            info[name] = dict(threshold=thr, tuneF1_oof=f1_oof, n_inputs=len(keys))
            f1_vote = E.prf(E.object_vote(Dt, oof >= thr, "add"), Dt["label"] == 1)[2]
            preds[name + " + object vote"] = (E.object_vote(Ds, pred, "add"), None)
            info[name + " + object vote"] = dict(tuneF1_oof=f1_vote)
            curves[f"{tr}|{name}"] = pr_curve(prob, gt)[0]
            print(tr, name, "P/R/F1", np.round(E.prf(pred, gt), 3), f"oof F1 {f1_oof:.3f}",
                  f"vote oof F1 {f1_vote:.3f}", f"{time.time() - t0:.0f}s", flush=True)
        kept[tr] = ({k: Ds[k] for k in SLIM}, preds, info)
        # per-point test predictions, for scripts/demo.py (not used for any number)
        np.savez_compressed(
            os.path.join(OUT, f"learned_test_points_{tr}{SUFFIX}.npz"),
            seq=Ds["seq"].astype(np.int16), frame=Ds["frame"].astype(np.int16),
            x=Ds["x"].astype(np.float32), y=Ds["y"].astype(np.float32),
            **{f"prob_{i}": preds[n][1].astype(np.float16)
               for i, n in enumerate(["Learned, no geometry", "Learned + geometry"])},
            **{f"pred_{i}": preds[n][0] for i, n in enumerate(["Learned, no geometry", "Learned + geometry"])})
        del Dt, Ds, Gt, Gs
        gc.collect()

    # object-frames seen by either tracker (common denominator)
    uni = {"moving": np.unique(np.concatenate([obj_keys(d, (d["label"] == 1) & (d["obj"] >= 0))
                                               for d, _, _ in kept.values()])),
           "lead": [np.unique(np.concatenate([obj_keys(d, lead_sel(d, lo, hi)) for d, _, _ in kept.values()]))
                    for lo, hi in RB]}
    res["n_moving_object_frames_test"] = int(len(uni["moving"]))
    res["n_lead_object_frames_test"] = [int(len(u)) for u in uni["lead"]]
    for tr, (Ds, preds, info) in kept.items():
        rows = {}
        for m, (pred, prob) in preds.items():
            rows[m] = score(Ds, pred, uni, prob)
            rows[m].update(info[m])
            print(tr, m, {k: round(v, 3) for k, v in rows[m].items() if isinstance(v, float)}, flush=True)
        res["trackers"][tr] = dict(table=rows, stats=tracker_stats(tr, labels),
                                   n_test=int(len(Ds["label"])), n_moving_test=int((Ds["label"] == 1).sum()),
                                   n_lead_test=int(Ds["lead"].sum()))
        print(tr, res["trackers"][tr]["stats"], flush=True)

    json.dump(res, open(os.path.join(OUT, f"learned{SUFFIX}.json"), "w"), indent=1, default=float)
    np.savez(os.path.join(OUT, f"learned_pr{SUFFIX}.npz"), **curves)
    figures(res, curves)
    print(f"done {time.time() - t0:.0f}s", flush=True)


def figures(res, curves):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 9, "legend.fontsize": 7})
    show = [("Pers. + grouping + robust persistent depth + object vote", "geometry (best)", "C0"),
            ("Learned, no geometry", "learned, no geometry", "C1"),
            ("Learned + geometry", "learned + geometry", "C2")]
    fig, ax = plt.subplots(figsize=(3.8, 3.6))
    for tr, ls in [("klt", "--"), ("cotracker", "-")]:
        tab = res["trackers"][tr]["table"]
        for m, lab, col in show:
            c = curves[f"{tr}|{m}"]
            ax.plot(c[:, 1], c[:, 0], ls, color=col, lw=1.3, label=f"{NAMES[tr]}, {lab}")
            ax.plot(tab[m]["R"], tab[m]["P"], "o", color=col, ms=4, mfc="none" if tr == "klt" else col)
    ax.set_xlabel("recall (moving points)")
    ax.set_ylabel("precision")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.grid(alpha=0.3)
    ax.legend(loc="lower left", frameon=False)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, f"learned_pr{SUFFIX}.pdf"))

    fig, ax = plt.subplots(figsize=(4.2, 3.2))
    bars = [(tr, m, f"{NAMES[tr]}, {lab}") for tr in TRACKERS for m, lab, _ in show]
    w = 0.13
    for j, (tr, m, lab) in enumerate(bars):
        ax.bar(np.arange(4) + (j - 2.5) * w, [b["obj_det"] for b in res["trackers"][tr]["table"][m]["lead"]],
               w, label=lab, color=f"C{j % 3}", hatch="//" if tr == "klt" else None,
               alpha=0.55 if tr == "klt" else 1.0)
    ax.set_xticks(range(4), ["<0.5", "0.5-0.9", "0.9-1.1", ">1.1"])
    ax.set_xlabel(r"lead vehicle speed ratio $v_o/v_c$")
    ax.set_ylabel("lead vehicle detected (object-frames)")
    ax.set_ylim(0, 1)
    ax.grid(alpha=0.3, axis="y")
    ax.legend(fontsize=6, ncol=2, loc="upper left")
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, f"learned_lead{SUFFIX}.pdf"))


if __name__ == "__main__":
    main()
