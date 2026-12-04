#!/usr/bin/env python3
"""Stopped-lead-car test set (to_do item 7).

The learned model could in principle flag "a car straight ahead in the lane" from image position
alone (a KITTI prior: the car in front usually drives). The clean counter-example is a car ahead
in our lane that does not move while we drive towards it. Seq 16 was the only case known; this
script searches all 21 training sequences for more, with the lead-vehicle geometry of
labels.py / lidar_labels.py but a static object instead of a moving one:
  - Car / Van / Truck, speed < V_STATIC (0.5 m/s, the static threshold of the labels),
  - in our lane and ahead (|X| < 2 m, 0 < Z < 40 m), heading within 20 deg of ours
    (or of the opposite direction with --any-heading),
  - ego speed > 1 m/s: we approach the stopped car. A second group, ego < 0.3 m/s, holds the
    cases where both are stopped (seq 16 is one: there the ego car never moves either).
Then, with --score, it trains the learned models (KLT tracks, LiDAR labels) with and without
image position and reports the fraction of the stopped car's points that each flags as moving.
0-9 cases are scored with out-of-fold predictions (5 folds split by sequence, as in learned.py),
10-20 cases with the model trained on 0-9. Lower is better: these points are static.

Writes <MR_RESULTS>/stopped_lead.json.
  python scripts/stopped_lead.py [--score]
"""
import argparse
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
import kitti  # noqa: E402
import labels as L  # noqa: E402

OUT = os.environ.get("MR_RESULTS", os.path.join(os.path.dirname(__file__), "..", "results"))
MIN_FRAMES = 5   # a case must last at least this many frames


def find_cases(any_heading=False, ego_moving=True):
    cases = []
    for seq in range(21):
        calib = kitti.load_calib(seq)
        T = kitti.camera_poses(seq, calib)
        n = kitti.n_frames(seq)
        labs = kitti.load_labels(seq)
        vel = L.object_speeds(labs, T, n)
        ego = np.gradient(T[:, :3, 3], axis=0) * kitti.FPS
        hits = {}
        for f, objs in labs.items():
            vc = float(np.linalg.norm(ego[f][:2]))
            if (vc <= 1.0) if ego_moving else (vc >= 0.3):
                continue
            for o in objs:
                if o.type not in L.LEAD_TYPES:
                    continue
                v = vel.get((f, o.track_id))
                if v is None or np.linalg.norm(v[:2]) >= L.V_STATIC:
                    continue
                cosh = -np.sin(o.ry)
                aligned = abs(cosh) if any_heading else cosh
                if abs(o.loc[0]) < 2.0 and 0 < o.loc[2] < 40 and aligned > np.cos(np.deg2rad(20)):
                    hits.setdefault(o.track_id, []).append((f, float(o.loc[2]), vc))
        for tid, h in hits.items():
            if len(h) >= MIN_FRAMES:
                fr = [x[0] for x in h]
                cases.append(dict(seq=seq, track_id=int(tid), ego="moving" if ego_moving else "stopped",
                                  n_frames=len(h), first=min(fr), last=max(fr),
                                  z_min=round(min(x[1] for x in h), 1), z_max=round(max(x[1] for x in h), 1),
                                  ego_mean=round(float(np.mean([x[2] for x in h])), 1),
                                  frames=fr))
    return cases


def score(cases):
    import evaluate as E
    import learned as Lr
    from sklearn.ensemble import HistGradientBoostingClassifier
    E.use_tracker("klt", "lidar")
    t0 = time.time()
    Dt, _ = Lr.load(E.TUNE)
    Ds, _ = Lr.load(E.TEST)
    print("loaded", f"{time.time() - t0:.0f}s", flush=True)

    def case_mask(D, c):
        return (D["seq"] == c["seq"]) & (D["obj"] == c["track_id"]) & np.isin(D["frame"], c["frames"]) \
            & (D["label"] == 0)

    yt = (Dt["label"] == 1).astype(int)
    seqs = np.unique(Dt["seq"])
    rows = {}
    for wg in (False, True):
        for drop in (False, True):
            name = ("learned + geometry" if wg else "learned, no geometry") + (", no position" if drop else "")
            Lr.DROP.clear()
            if drop:
                Lr.DROP.update({"m_x", "m_y"})
            Xt, keys = Lr.inputs(Dt, wg)
            oof = np.zeros(len(yt))
            for k in range(Lr.FOLDS):
                h = np.isin(Dt["seq"], seqs[k::Lr.FOLDS])
                oof[h] = HistGradientBoostingClassifier(**Lr.HGB).fit(Xt[~h], yt[~h]).predict_proba(Xt[h])[:, 1]
            thr, _ = Lr.best_threshold(oof, yt)
            clf = HistGradientBoostingClassifier(**Lr.HGB).fit(Xt, yt)
            del Xt
            Xs, _ = Lr.inputs(Ds, wg)
            ps = clf.predict_proba(Xs)[:, 1] >= thr
            del Xs
            pt = oof >= thr
            per = []
            for c in cases:
                D, p = (Dt, pt) if c["seq"] < 10 else (Ds, ps)
                m = case_mask(D, c)
                per.append(dict(seq=c["seq"], track_id=c["track_id"], n_points=int(m.sum()),
                                flagged=float(p[m].mean()) if m.any() else float("nan")))
            allm = [(c, case_mask(Dt if c["seq"] < 10 else Ds, c)) for c in cases]
            tot = sum(int(m.sum()) for _, m in allm)
            fl = sum(int((pt if c["seq"] < 10 else ps)[m].sum()) for c, m in allm)
            test_m = [(c, m) for c, m in allm if c["seq"] >= 10]
            tt = sum(int(m.sum()) for _, m in test_m)
            tf = sum(int(ps[m].sum()) for _, m in test_m)
            grp = {}
            for eg in ("moving", "stopped"):
                ms = [(c, m) for c, m in allm if c["ego"] == eg]
                gt_ = sum(int(m.sum()) for _, m in ms)
                gf_ = sum(int((pt if c["seq"] < 10 else ps)[m].sum()) for c, m in ms)
                grp[f"flagged_ego_{eg}"], grp[f"n_points_ego_{eg}"] = gf_ / max(gt_, 1), gt_
            rows[name] = dict(threshold=thr, flagged_all=fl / max(tot, 1), n_points_all=tot,
                              flagged_test=tf / max(tt, 1), n_points_test=tt, **grp, per_case=per)
            print(name, f"flagged {fl / max(tot, 1):.3f} of {tot} (test {tf / max(tt, 1):.3f} of {tt})",
                  f"{time.time() - t0:.0f}s", flush=True)
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--any-heading", action="store_true", help="also accept oncoming parked cars")
    ap.add_argument("--score", action="store_true", help="train the learned models and score the cases")
    a = ap.parse_args()
    # main set: we drive towards a stopped car; second set: both stopped (seq 16 is one of these,
    # a homography frame pair, where no geometric test can see anything either)
    cases = find_cases(a.any_heading, True) + find_cases(a.any_heading, False)
    for c in cases:
        print({k: v for k, v in c.items() if k != "frames"})
    res = dict(rule="Car/Van/Truck, speed < 0.5 m/s, |X| < 2 m, 0 < Z < 40 m, heading within 20 deg"
               + (" (either direction)" if a.any_heading else "") + ", ego > 1 m/s, >= 5 frames",
               cases=cases)
    if a.score:
        res["scores"] = score(cases)
    os.makedirs(OUT, exist_ok=True)
    json.dump(res, open(os.path.join(OUT, "stopped_lead.json"), "w"), indent=1, default=float)


if __name__ == "__main__":
    main()
