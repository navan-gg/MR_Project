#!/usr/bin/env python3
"""Failure cases of the geometric pipeline (final report). KLT tracks, LiDAR labels, test
sequences 10-20, the headline method at the thresholds chosen on 0-9
(results/lidar/results.json).

  1. where the false alarms come from: epipolar part, depth part or both; for depth-flagged
     static points, how far the SGBM disparity is from the LiDAR one;
  2. where the misses are: by ego speed, distance (LiDAR) and lead vehicle;
  3. three example frames drawn on the image (most false alarms in one frame, a missed slow
     lead car, most missed moving points in one frame).

Writes <MR_RESULTS>/lidar/failure_cases.json and failure_cases.png.
  python scripts/failure_cases.py
"""
import json
import os
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
import evaluate as E  # noqa: E402
import kitti  # noqa: E402

METHOD = "Pers. + grouping + robust persistent depth + object vote"


def frac(a):
    return float(np.mean(a)) if len(a) else float("nan")


def main():
    E.DIAG = True
    E.use_tracker("klt", "lidar")
    out_dir = E.OUT
    chosen = json.load(open(os.path.join(out_dir, "results.json")))["chosen"][METHOD]
    tau, kappa = chosen
    D = E.load(E.TEST)
    G = E.frame_groups(D)
    D["seg"] = E.segments(D, G)
    pred = E.predict(D, G, METHOD, tau, kappa)
    epi = E.predict(D, G, "Persistence (5) + grouping", tau, None) if False else \
        E.group_filter(D, np.nan_to_num(D["pers5"], nan=0.0) > tau, G)
    dep = D["z4p"] > kappa
    gt, st = D["label"] == 1, D["label"] == 0
    fp, fn = pred & st, ~pred & gt
    fx_b = {s: (lambda d: float(d["fx"]) * float(d["baseline"]))(np.load(os.path.join(E.CACHE, f"seq{s:04d}.npz")))
            for s in E.TEST}
    fb = np.array([fx_b[int(s)] for s in D["seq"]])
    has_l = np.isfinite(D["zl"]) & (D["dvalid"] >= E.STEREO_MIN_VALID) & np.isfinite(D["z"])
    disp_err = np.abs(fb / D["z"] - fb / D["zl"])  # disparity error of SGBM vs LiDAR, px
    res = dict(method=METHOD, tau=tau, kappa=kappa, n_test=int(len(gt)), n_moving=int(gt.sum()),
               n_static=int(st.sum()), n_fp=int(fp.sum()), n_fn=int(fn.sum()))
    # 1. false alarms
    res["fp_source"] = dict(epipolar_only=frac((epi & ~dep)[fp]), depth_only=frac((dep & ~epi)[fp]),
                            both=frac((epi & dep)[fp]), neither_vote_only=frac((~epi & ~dep)[fp]))
    dfp = fp & dep & has_l
    tn = st & ~pred & has_l
    res["fp_depth_disp_err"] = dict(
        n_with_lidar=int(dfp.sum()), median_px=float(np.median(disp_err[dfp])),
        frac_gt_1px=frac(disp_err[dfp] > 1.0), frac_gt_2px=frac(disp_err[dfp] > 2.0),
        tn_median_px=float(np.median(disp_err[tn])), tn_frac_gt_1px=frac(disp_err[tn] > 1.0))
    res["fp_rate_static"] = frac(pred[st])
    res["fp_by_ego"] = [dict(lo=lo, hi=hi, share_of_fp=frac(((D["ego"] >= lo) & (D["ego"] < hi))[fp]),
                             static_flag_rate=frac(pred[st & (D["ego"] >= lo) & (D["ego"] < hi)]),
                             depth_share=frac(dep[fp & (D["ego"] >= lo) & (D["ego"] < hi)]))
                        for lo, hi in [(0, 1), (1, 5), (5, 10), (10, 100)]]
    # 2. misses
    bins = [(0, 1), (1, 5), (5, 10), (10, 100)]
    res["recall_by_ego"] = [dict(lo=lo, hi=hi, n=int((gt & (D["ego"] >= lo) & (D["ego"] < hi)).sum()),
                                 R=frac(pred[gt & (D["ego"] >= lo) & (D["ego"] < hi)])) for lo, hi in bins]
    zb = [(0, 10), (10, 20), (20, 40), (40, 1e9)]
    zl = np.where(np.isfinite(D["zl"]), D["zl"], np.nan)
    res["recall_by_distance"] = [dict(lo=lo, hi=hi, n=int((gt & (zl >= lo) & (zl < hi)).sum()),
                                      R=frac(pred[gt & (zl >= lo) & (zl < hi)])) for lo, hi in zb]
    res["recall_no_lidar_depth"] = frac(pred[gt & ~np.isfinite(zl)])
    res["fn_lead_frac"] = frac(D["lead"][fn])
    res["fn_no_stereo_frac"] = frac((D["dvalid"] < E.STEREO_MIN_VALID)[fn])
    res["recall_no_stereo"] = frac(pred[gt & (D["dvalid"] < E.STEREO_MIN_VALID)])
    res["recall_with_stereo"] = frac(pred[gt & (D["dvalid"] >= E.STEREO_MIN_VALID)])
    # 3. example frames
    key = D["seq"].astype(np.int64) * 100000 + D["frame"]
    uk, inv = np.unique(key, return_inverse=True)
    n_fp = np.bincount(inv, weights=fp, minlength=len(uk))
    n_fn = np.bincount(inv, weights=fn, minlength=len(uk))
    slow_lead = D["lead"] & (D["ratio"] >= 0.5) & (D["ratio"] < 0.9)
    n_sl = np.bincount(inv, weights=slow_lead, minlength=len(uk))
    n_sl_hit = np.bincount(inv, weights=slow_lead & pred, minlength=len(uk))
    ex = {}
    ex["false alarms"] = int(uk[np.argmax(n_fp)])
    cand = np.flatnonzero((n_sl >= 15) & (n_sl_hit == 0))
    ex["missed slow lead car"] = int(uk[cand[np.argmax(n_sl[cand])]]) if len(cand) else None
    used = {k // 100000 for k in ex.values() if k is not None}
    other = np.array([k // 100000 not in used for k in uk])
    ex["missed movers"] = int(uk[np.flatnonzero(other)[np.argmax(n_fn[other])]])
    res["examples"] = {}
    panels = []
    for name, k in ex.items():
        if k is None:
            continue
        s, f = divmod(k, 100000)
        i = np.flatnonzero(key == k)
        res["examples"][name] = dict(seq=int(s), frame=int(f), n_fp=int(fp[i].sum()), n_fn=int(fn[i].sum()),
                                     n_tp=int((pred & gt)[i].sum()), ego=float(D["ego"][i][0]),
                                     lead_ratio=float(np.nanmedian(D["ratio"][i][D["lead"][i]]))
                                     if D["lead"][i].any() else None,
                                     fp_epipolar=int((fp & epi)[i].sum()), fp_depth=int((fp & dep)[i].sum()),
                                     fp_disp_err_median=float(np.nanmedian(np.where(has_l, disp_err, np.nan)[i][fp[i]]))
                                     if fp[i].any() else None)
        img = kitti.load_image(int(s), int(f), 2, gray=False)
        for j in i:
            p = (int(round(D["x"][j])), int(round(D["y"][j])))
            if pred[j] and gt[j]:
                cv2.circle(img, p, 3, (0, 200, 0), -1)          # TP green
            elif fp[j]:
                cv2.circle(img, p, 3, (0, 0, 255), -1)          # FP red
            elif fn[j]:
                cv2.circle(img, p, 3, (255, 128, 0), -1)        # FN blue
            elif st[j]:
                cv2.circle(img, p, 1, (200, 200, 200), -1)      # TN grey
        cv2.rectangle(img, (0, 0), (560, 32), (0, 0, 0), -1)
        cv2.putText(img, f"seq {s:02d} frame {f}: {name}", (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.7,
                    (255, 255, 255), 2, cv2.LINE_AA)
        panels.append(img[:, :1240])
    w = min(p.shape[1] for p in panels)
    cv2.imwrite(os.path.join(out_dir, "failure_cases.png"), np.vstack([p[:370, :w] for p in panels]))
    json.dump(res, open(os.path.join(out_dir, "failure_cases.json"), "w"), indent=1, default=float)
    print(json.dumps(res, indent=1, default=float))


if __name__ == "__main__":
    main()
