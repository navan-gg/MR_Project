#!/usr/bin/env python3
"""Compare a results folder with the numbers printed in the final report.

Usage: python scripts/check_results.py [results_folder]    (default: $MR_RESULTS or results/local_rerun)

Prints one line per number: the report value, the value in the folder, and OK / DIFF / missing.
Numbers are compared at the precision the report prints them.
"""
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
FULL = "Pers. + grouping + robust persistent depth + object vote"

# (where in the report, file, path into the JSON, report value, decimals)
CHECKS = [
    # Table 1, geometric methods, KLT, LiDAR labels
    ("T1 (a) epipolar (t,t+1) F1", "lidar/results.json", ["table", "Epipolar (2 frames)", "F1"], 0.327, 3),
    ("T1 (a) epipolar (t,t+1) AP", "lidar/results.json", ["table", "Epipolar (2 frames)", "AP"], 0.270, 3),
    ("T1 (b) epipolar (t,t+2) F1", "lidar/results.json", ["table", "Epipolar, gap 2", "F1"], 0.326, 3),
    ("T1 (c) epipolar (t,t+4) F1", "lidar/results.json", ["table", "Epipolar, gap 4", "F1"], 0.285, 3),
    ("T1 (d) persistence N=5 F1", "lidar/results.json", ["table", "Persistence (5 frames)", "F1"], 0.318, 3),
    ("T1 (e) persistence + grouping F1", "lidar/results.json", ["table", "Persistence (5) + grouping", "F1"], 0.360, 3),
    ("T1 (f) depth only, mid-term noise F1", "lidar/results.json", ["table", "Depth test only (gap 4) + grouping", "F1"], 0.507, 3),
    ("T1 (g) (e) + depth, mid-term noise F1", "lidar/results.json", ["table", "Pers. (5) + grouping + depth", "F1"], 0.575, 3),
    ("T1 (h) (e) + robust depth F1", "lidar/results.json", ["table", "Pers. + grouping + robust depth", "F1"], 0.579, 3),
    ("T1 (i) (e) + robust persistent depth F1", "lidar/results.json", ["table", "Pers. + grouping + robust persistent depth", "F1"], 0.604, 3),
    ("T1 (j) full pipeline F1", "lidar/results.json", ["table", FULL, "F1"], 0.605, 3),
    ("T1 (j) full pipeline AP", "lidar/results.json", ["table", FULL, "AP"], 0.455, 3),
    ("T1 (k) full pipeline, E, F1", "lidar/essential/results.json", ["table", FULL, "F1"], 0.635, 3),
    ("T1 (k) full pipeline, E, AP", "lidar/essential/results.json", ["table", FULL, "AP"], 0.460, 3),
    # Table 1, learned
    ("T1 (l) learned, no geometry F1", "lidar/learned.json", ["trackers", "klt", "table", "Learned, no geometry", "F1"], 0.585, 3),
    ("T1 (m) learned + geometry F1", "lidar/learned.json", ["trackers", "klt", "table", "Learned + geometry", "F1"], 0.784, 3),
    ("T1 (m) learned + geometry AP", "lidar/learned.json", ["trackers", "klt", "table", "Learned + geometry", "AP"], 0.869, 3),
    ("T1 (n) learned, no geometry, no position F1", "lidar/learned_nopos.json", ["trackers", "klt", "table", "Learned, no geometry", "F1"], 0.452, 3),
    ("T1 (o) learned + geometry, no position F1", "lidar/learned_nopos.json", ["trackers", "klt", "table", "Learned + geometry", "F1"], 0.728, 3),
    ("T1 (o) learned + geometry, no position AP", "lidar/learned_nopos.json", ["trackers", "klt", "table", "Learned + geometry", "AP"], 0.786, 3),
    # Table 1, CoTracker3
    ("T1 (p) full pipeline, CoTracker3 F1", "lidar/cotracker/results.json", ["table", FULL, "F1"], 0.525, 3),
    ("T1 (q) learned + geometry, CoTracker3 F1", "lidar/learned.json", ["trackers", "cotracker", "table", "Learned + geometry", "F1"], 0.743, 3),
    # Table 2, lead vehicle point recall, full pipeline (F)
    ("T2 full pipeline lead R, v_o/v_c < 0.5", "lidar/results.json", ["lead", FULL, 0, "R"], 0.11, 2),
    ("T2 full pipeline lead R, 0.5-0.9", "lidar/results.json", ["lead", FULL, 1, "R"], 0.24, 2),
    ("T2 full pipeline lead R, 0.9-1.1", "lidar/results.json", ["lead", FULL, 2, "R"], 0.68, 2),
    ("T2 full pipeline lead R, > 1.1", "lidar/results.json", ["lead", FULL, 3, "R"], 0.54, 2),
    # Table 3, ablation of the no-position learned model
    ("T3 all inputs F1", "lidar/learned_ablation.json", ["drop", "none (full model)", "F1"], 0.728, 3),
    ("T3 - epipolar scores F1", "lidar/learned_ablation.json", ["drop", "epipolar", "F1"], 0.686, 3),
    ("T3 - depth F1", "lidar/learned_ablation.json", ["drop", "depth", "F1"], 0.455, 3),
    ("T3 - flow F1", "lidar/learned_ablation.json", ["drop", "flow", "F1"], 0.683, 3),
    ("T3 - neighbourhood context F1", "lidar/learned_ablation.json", ["drop", "neighbours", "F1"], 0.623, 3),
    # alternatives that did not help
    ("Kundu FVB, persistence + grouping F1", "lidar/kundu/results.json", ["table", "Kundu: persistence (5) + grouping", "F1"], 0.354, 3),
    ("Kundu FVB, two frames F1", "lidar/kundu/results.json", ["table", "Kundu: epipolar + FVB (OXTS, 2 frames)", "F1"], 0.324, 3),
    ("Trifocal transfer F1", "lidar/trifocal/results.json", ["table", "Trifocal transfer (t, t+2, t+4)", "F1"], 0.155, 3),
    ("Trifocal transfer + grouping F1", "lidar/trifocal/results.json", ["table", "Trifocal transfer + grouping", "F1"], 0.183, 3),
    ("Trifocal in the full pipeline F1", "lidar/trifocal/results.json", ["table", "Trifocal + grouping + robust persistent depth + object vote", "F1"], 0.538, 3),
    ("LiDAR depth in the depth test F1", "lidar/depth_lidar/results.json", ["table", FULL, "F1"], 0.571, 3),
    # stopped car ahead, failure cases
    ("Stopped car: learned no geometry, with position", "stopped_lead.json", ["scores", "learned, no geometry", "flagged_test"], 0.079, 3),
    ("Stopped car: learned no geometry, no position", "stopped_lead.json", ["scores", "learned, no geometry, no position", "flagged_test"], 0.002, 3),
    ("Stopped car: learned + geometry, no position", "stopped_lead.json", ["scores", "learned + geometry, no position", "flagged_test"], 0.036, 3),
    ("Failure cases: static points flagged", "lidar/failure_cases.json", ["fp_rate_static"], 0.020, 3),
    # Appendix Table A3, stereo (mid-term) labels
    ("A3 full pipeline, stereo labels F1", "results.json", ["table", FULL, "F1"], 0.661, 3),
    ("A3 learned + geometry, stereo labels F1", "learned.json", ["trackers", "klt", "table", "Learned + geometry", "F1"], 0.809, 3),
    ("A3 learned + geometry, no position, stereo F1", "learned_nopos.json", ["trackers", "klt", "table", "Learned + geometry", "F1"], 0.777, 3),
]


def get(d, path):
    for p in path:
        d = d[p]
    return d


def main():
    root = sys.argv[1] if len(sys.argv) > 1 else os.environ.get(
        "MR_RESULTS", os.path.join(HERE, "..", "results", "local_rerun"))
    cache = {}
    n_ok = n_diff = n_miss = 0
    print(f"results folder: {os.path.abspath(root)}\n")
    print(f"{'report item':48s} {'report':>7s} {'yours':>7s}")
    for name, f, path, want, dec in CHECKS:
        p = os.path.join(root, f)
        try:
            if p not in cache:
                cache[p] = json.load(open(p))
            got = float(get(cache[p], path))
        except (OSError, KeyError, IndexError, TypeError, ValueError):
            print(f"{name:48s} {want:7.{dec}f} {'-':>7s}  missing ({f})")
            n_miss += 1
            continue
        ok = round(got, dec) == round(want, dec)
        n_ok += ok
        n_diff += not ok
        print(f"{name:48s} {want:7.{dec}f} {got:7.{dec}f}  {'OK' if ok else 'DIFF'}")
    print(f"\n{n_ok} match, {n_diff} differ, {n_miss} missing (of {len(CHECKS)})")
    sys.exit(1 if n_diff else 0)


if __name__ == "__main__":
    main()
