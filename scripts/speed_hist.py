#!/usr/bin/env python3
"""Histogram of labelled object speeds (world frame, via OXTS) over all KITTI training sequences.
Used to pick the static / moving thresholds. Writes results/speed_hist.json."""
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
import kitti  # noqa: E402
import labels as L  # noqa: E402

EDGES = [0, 0.25, 0.5, 0.75, 1.0, 2.0, 5.0, 1e9]


def main():
    out = {}
    for seq in range(21):
        T = kitti.camera_poses(seq)
        labs = kitti.load_labels(seq)
        vel = L.object_speeds(labs, T, 0)
        types = {(f, o.track_id): o.type for f, objs in labs.items() for o in objs}
        for key, v in vel.items():
            out.setdefault(types[key], []).append(float(np.linalg.norm(v[:2])))
    hist = {t: np.histogram(v, EDGES)[0].tolist() for t, v in out.items()}
    json.dump({"edges": EDGES, "hist": hist},
              open(os.path.join(os.environ.get("MR_RESULTS", os.path.join(os.path.dirname(__file__), "..", "results")), "speed_hist.json"), "w"))
    for t in ("Car", "Van", "Truck", "Pedestrian", "Cyclist"):
        print(t, hist.get(t))


if __name__ == "__main__":
    main()
