#!/usr/bin/env python3
"""Studies of the learned + geometry classifier (to_do items 2 and 6). Same protocol as
learned.py: train on 0-9, threshold from 5-fold out-of-fold predictions on 0-9 (split by
sequence), numbers on 10-20, LiDAR labels by default. Image position (m_x, m_y) is always left
out (the no-position model is the main result, to_do item 1).

  --study ablation  drop one input group at a time (epipolar, depth, flow, neighbours), and
                    train on 2 / 5 / 10 of the tuning sequences (3 random draws for 2 and 5)
  --study history   add summaries of the last N frames of each track, N in {8, 16, 32}
                    (evaluate.track_history), for KLT and CoTracker3: F1 / AP against N

Writes <MR_RESULTS>/lidar/learned_<study>.json (+ learned_history.pdf).
  python scripts/learned_study.py --study ablation
  python scripts/learned_study.py --study history
"""
import argparse
import gc
import json
import os
import re
import sys
import time

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier

sys.path.insert(0, os.path.dirname(__file__))
import evaluate as E  # noqa: E402
import learned as Lr  # noqa: E402

POSITION = {"m_x", "m_y"}
GROUPS = {  # regular expressions on the input names; context inputs are matched by what they summarise
    "epipolar": r"^g_(nb_|d_)?(g_)?(samp|pers5|inlier|frame_samp)",
    "depth": r"^(g_(nb_|d_)?(g_)?(z\d|z4r|z4p|zr_signed)|m_(nb_|d_)?(m_)?(idep|dspread|dvalid))",
    "flow": r"^m_(nb_|d_)?(m_)?f[xy]",
    "neighbours": r"^[gm]_(nb|d)_",
}


def keys_of(D, drop=()):
    return sorted(k for k in D if k[:2] in ("g_", "m_") and k not in POSITION
                  and not any(re.match(GROUPS[g], k) for g in drop))


def fit_eval(Dt, Ds, keys, train_seqs=None, t0=0.0, tag=""):
    tr = np.ones(len(Dt["label"]), bool) if train_seqs is None else np.isin(Dt["seq"], train_seqs)
    Xt = np.stack([Dt[k][tr] for k in keys], 1)
    yt = (Dt["label"][tr] == 1).astype(int)
    st = Dt["seq"][tr]
    seqs = np.unique(st)
    folds = min(Lr.FOLDS, len(seqs))
    oof = np.zeros(len(yt))
    for k in range(folds):
        h = np.isin(st, seqs[k::folds])
        oof[h] = HistGradientBoostingClassifier(**Lr.HGB).fit(Xt[~h], yt[~h]).predict_proba(Xt[h])[:, 1]
    thr, f1_oof = Lr.best_threshold(oof, yt)
    clf = HistGradientBoostingClassifier(**Lr.HGB).fit(Xt, yt)
    del Xt
    Xs = np.stack([Ds[k] for k in keys], 1)
    prob = clf.predict_proba(Xs)[:, 1]
    del Xs
    gt = Ds["label"] == 1
    pred = prob >= thr
    P, R, F = E.prf(pred, gt)
    lead = [float(np.mean(pred[Lr.lead_sel(Ds, lo, hi)])) if Lr.lead_sel(Ds, lo, hi).any() else float("nan")
            for lo, hi in Lr.RB]
    row = dict(P=P, R=R, F1=F, AP=Lr.pr_curve(prob, gt)[1], tuneF1_oof=f1_oof, threshold=thr,
               n_inputs=len(keys), lead_R=lead, train_seqs=None if train_seqs is None else [int(s) for s in train_seqs])
    print(tag, {k: round(v, 3) for k, v in row.items() if isinstance(v, float)}, f"{time.time() - t0:.0f}s", flush=True)
    return row


def ablation(out, t0):
    E.use_tracker("klt", "lidar")
    Dt, _ = Lr.load(E.TUNE)
    Ds, _ = Lr.load(E.TEST)
    print("loaded", f"{time.time() - t0:.0f}s", flush=True)
    res = {"groups": GROUPS, "drop": {}, "train_size": {}}
    full = keys_of(Dt)
    res["drop"]["none (full model)"] = fit_eval(Dt, Ds, full, t0=t0, tag="full")
    for g in GROUPS:
        ks = keys_of(Dt, (g,))
        res["drop"][g] = fit_eval(Dt, Ds, ks, t0=t0, tag=f"drop {g}")
        res["drop"][g]["dropped_inputs"] = sorted(set(full) - set(ks))
        json.dump(res, open(out, "w"), indent=1, default=float)
    rng = np.random.default_rng(0)
    for n in (2, 5):
        res["train_size"][str(n)] = [fit_eval(Dt, Ds, full, np.sort(rng.choice(E.TUNE, n, replace=False)), t0,
                                              f"train {n}") for _ in range(3)]
        json.dump(res, open(out, "w"), indent=1, default=float)
    res["train_size"]["10"] = [res["drop"]["none (full model)"]]
    json.dump(res, open(out, "w"), indent=1, default=float)


def history(out, t0, trackers):
    res = json.load(open(out)) if os.path.exists(out) else {}
    for tr in trackers:
        res.setdefault(tr, {})
        for N in (0, 8, 16, 32):
            if str(N) in res[tr]:
                continue
            E.HISTORY = (N,) if N else ()
            E.use_tracker(tr, "lidar")
            Dt, _ = Lr.load(E.TUNE)
            Ds, _ = Lr.load(E.TEST)
            print(tr, N, "loaded", f"{time.time() - t0:.0f}s", flush=True)
            res[tr][str(N)] = fit_eval(Dt, Ds, keys_of(Dt), t0=t0, tag=f"{tr} history {N}")
            json.dump(res, open(out, "w"), indent=1, default=float)
            del Dt, Ds
            gc.collect()
    E.HISTORY = ()
    figure(res, out.replace(".json", ".pdf"))


def figure(res, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axs = plt.subplots(1, 2, figsize=(6.4, 2.6))
    for tr, st in (("klt", "o--"), ("cotracker", "s-")):
        if tr not in res:
            continue
        Ns = sorted(int(n) for n in res[tr])
        for ax, key in zip(axs, ("F1", "AP")):
            ax.plot(Ns, [res[tr][str(n)][key] for n in Ns], st, ms=4, label=Lr.NAMES[tr])
    for ax, key in zip(axs, ("F1", "AP")):
        ax.set_xlabel("track history N (frames, 0 = none)")
        ax.set_ylabel(f"{key} (test 10-20)")
        ax.set_xticks([0, 8, 16, 32])
        ax.grid(alpha=0.3)
    axs[0].legend(frameon=False)
    fig.tight_layout()
    fig.savefig(path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--study", choices=["ablation", "history"], required=True)
    ap.add_argument("--trackers", default="klt,cotracker")
    a = ap.parse_args()
    out_dir = os.path.join(Lr.OUT, "lidar")
    os.makedirs(out_dir, exist_ok=True)
    out = os.path.join(out_dir, f"learned_{a.study}.json")
    t0 = time.time()
    if a.study == "ablation":
        ablation(out, t0)
    else:
        history(out, t0, a.trackers.split(","))
    print(f"done {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
