#!/usr/bin/env python3
"""Show what each model flags on a KITTI frame, next to the ground truth.

Panels (KLT tracks by default, LiDAR labels, thresholds chosen on sequences 0-9):
  ground truth | epipolar test (t, t+1) | persistence + grouping
  full geometric pipeline (F) | full pipeline (essential matrix) | learned + geometry, no position
Colours in the model panels: green = moving point found, red = false alarm, blue = moving point
missed, grey = static and not flagged. Ground truth: magenta = lead vehicle, orange = other moving,
grey = static. A panel is skipped when its results are not there yet (run scripts/run_all.sh).

Usage:
  python scripts/demo.py --seq 20 --frame 288                # window: d/space next, a previous, q quit
  python scripts/demo.py --seq 20 --frame 288 --save demo.png
  python scripts/demo.py --seq 10 --frame 100 --tracker cotracker
Good frames: seq 20 frame 288 (slow lead car), seq 18 frame 300 (traffic), seq 20 frame 803
(creeping in a queue: the depth test's worst false alarms), seq 16 (a stopped car ahead).
Only the test sequences 10-20 have learned predictions.
"""
import argparse
import json
import os
import sys

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "src"))
import evaluate as E  # noqa: E402
import kitti  # noqa: E402

FULL = "Pers. + grouping + robust persistent depth + object vote"
GEO = [("Epipolar test (t, t+1)", "Epipolar (2 frames)", "F"),
       ("Persistence + grouping", "Persistence (5) + grouping", "F"),
       ("Full pipeline, F", FULL, "F"),
       ("Full pipeline, essential matrix", FULL, "essential")]


def results_dir(arg):
    for d in [arg, os.environ.get("MR_RESULTS"), os.path.join(HERE, "..", "results", "local_rerun"),
              os.path.join(HERE, "..", "results", "win_rerun")]:
        if d and os.path.exists(os.path.join(d, "lidar", "results.json")):
            return d
    sys.exit("no results found: run scripts/run_all.sh (or pass --results)")


class Sequence:
    """All points of one sequence with every model's decision."""

    def __init__(self, seq, tracker, res):
        self.seq = seq
        sub = "cotracker" if tracker == "cotracker" else ""
        E.use_tracker(tracker, "lidar")
        self.panels = []  # (title, D, pred)
        for title, method, model in GEO:
            path = os.path.join(res, "lidar", sub, "essential" if model == "essential" else "", "results.json")
            if not os.path.exists(path):
                continue
            tau, kappa = json.load(open(path))["chosen"][method]
            E.MODEL = model
            try:
                D = E.features(seq)
            except FileNotFoundError:
                continue
            D["seg"] = E.segments(D, E.frame_groups(D))
            self.panels.append((f"{title}  (tau {tau:.2g}" + (f", kappa {kappa})" if kappa else ")"),
                                D, E.predict(D, E.frame_groups(D), method, tau, kappa)))
        E.MODEL = "F"
        self.D = self.panels[0][1] if self.panels else E.features(seq)
        pts = os.path.join(res, "lidar", f"learned_test_points_{tracker}_nopos.npz")
        if os.path.exists(pts):
            L = np.load(pts)
            s = L["seq"] == seq
            if s.any():
                # same rows as features(seq): match by frame and position
                key = {(int(f), round(float(x), 2), round(float(y), 2)): bool(p)
                       for f, x, y, p in zip(L["frame"][s], L["x"][s], L["y"][s], L["pred_1"][s])}
                D = self.D
                pred = np.array([key.get((int(f), round(float(np.float32(x)), 2),
                                          round(float(np.float32(y)), 2)), False)
                                 for f, x, y in zip(D["frame"], D["x"], D["y"])])
                self.panels.append(("Learned + geometry, no position", D, pred))
        self.frames = np.unique(self.D["frame"])


def draw(seq_data, frame, tracker):
    import matplotlib.pyplot as plt
    img = cv2.cvtColor(kitti.load_image(seq_data.seq, frame, 2, gray=False), cv2.COLOR_BGR2RGB)
    n = 1 + len(seq_data.panels)
    rows = (n + 1) // 2
    fig = plt.gcf()
    fig.clf()
    D = seq_data.D
    s = D["frame"] == frame
    ax = fig.add_subplot(rows, 2, 1)
    ax.imshow(img)
    lab, lead = D["label"][s], D["lead"][s]
    for m, c, sz in [((lab == 0), "0.75", 3), ((lab == 1) & ~lead, "orange", 9), (lead, "magenta", 9)]:
        ax.scatter(D["x"][s][m], D["y"][s][m], s=sz, c=c, linewidths=0)
    ax.set_title(f"Ground truth (LiDAR): {int((lab == 1).sum())} moving of {int(s.sum())} points",
                 fontsize=9)
    ax.axis("off")
    for i, (title, Dp, pred) in enumerate(seq_data.panels):
        ax = fig.add_subplot(rows, 2, i + 2)
        ax.imshow(img)
        sp = Dp["frame"] == frame
        gt, p = Dp["label"][sp] == 1, pred[sp]
        x, y = Dp["x"][sp], Dp["y"][sp]
        for m, c, sz in [(~gt & ~p, "0.75", 3), (gt & ~p, "dodgerblue", 9), (~gt & p, "red", 9),
                         (gt & p, "lime", 9)]:
            ax.scatter(x[m], y[m], s=sz, c=c, linewidths=0)
        ax.set_title(f"{title}: found {int((gt & p).sum())}/{int(gt.sum())}, "
                     f"false alarms {int((~gt & p).sum())}", fontsize=9)
        ax.axis("off")
    fig.suptitle(f"KITTI tracking seq {seq_data.seq}, frame {frame}, {tracker.upper()} tracks   "
                 "(green found, red false alarm, blue missed, grey static)", fontsize=10)
    fig.tight_layout()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--seq", type=int, default=20)
    ap.add_argument("--frame", type=int, default=288)
    ap.add_argument("--tracker", choices=["klt", "cotracker"], default="klt")
    ap.add_argument("--results", help="results folder (default: $MR_RESULTS, results/local_rerun)")
    ap.add_argument("--save", help="write this frame to an image file instead of opening a window")
    a = ap.parse_args()
    import matplotlib
    if a.save:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    res = results_dir(a.results)
    print(f"results: {os.path.abspath(res)}; loading seq {a.seq}...", flush=True)
    sd = Sequence(a.seq, a.tracker, res)
    frames = sd.frames
    i = int(np.argmin(np.abs(frames - a.frame)))
    plt.figure(figsize=(16, 2.6 * ((len(sd.panels) + 2) // 2) + 0.6))
    draw(sd, frames[i], a.tracker)
    if a.save:
        plt.savefig(a.save, dpi=110)
        print("wrote", a.save)
        return

    def key(ev):
        nonlocal i
        if ev.key in ("d", " ", "right"):
            i = min(i + 1, len(frames) - 1)
        elif ev.key in ("a", "left"):
            i = max(i - 1, 0)
        elif ev.key == "q":
            plt.close("all")
            return
        else:
            return
        draw(sd, frames[i], a.tracker)
        plt.gcf().canvas.draw_idle()

    plt.gcf().canvas.mpl_connect("key_press_event", key)
    plt.show()


if __name__ == "__main__":
    main()
