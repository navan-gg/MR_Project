# To do (after the mid-term)

Status as of 3 Dec 2026. Thresholds and models are always chosen on sequences 0-9 and reported on
10-20. Every number below comes from `results/`; see AGENTS.md for how each was produced.

## Where we are

Best methods, test sequences 10-20, LiDAR ground truth (`results/lidar/`):

| Method | KLT F1 | CoTracker3 F1 | KLT AP |
|---|---|---|---|
| Geometry (pers. + grouping + robust depth + object vote) | 0.605 | 0.525 | 0.455 |
| Learned, no geometry | 0.585 | 0.531 | 0.663 |
| Learned + geometry | 0.784 | 0.743 | 0.869 |
| Learned + geometry, no image position (KLT only, ablation) | 0.728 | - | - |

- With stereo labels (`results/`): geometry 0.661, learned + geometry 0.809 (KLT).
- The no-position learned + geometry model keeps lead-car recall (0.61 / 0.88 / 0.89 / 0.92
  over v_o/v_c < 0.5, 0.5-0.9, 0.9-1.1, > 1.1) and flags only 0.4% of the stopped car ahead
  in seq 16.
- The no-position numbers are from a one-off check and are not in `results/` yet (item 1).

## Next

1. [ ] Rerun `learned.py` (both label sets) without image position (`m_x`, `m_y`) and make that
       the main learned result; keep the with-position row as an ablation.
2. [ ] Long track histories: summarise each track over the last 8 / 16 / 32 frames and plot F1
       against history length for KLT and CoTracker3. This is the direct test of whether
       CoTracker's longer tracks help (median track length 35 vs 14 frames).
3. [ ] CoTracker3 precision: refine each step with KLT at full resolution and drop points that
       fail KLT's forward-backward check. Refinement alone cut the static-point error gap by
       about 40% on seq 5.
4. [ ] Small sequence model (GRU or 1D CNN over the raw track), only if item 2 shows that
       history helps.
5. [ ] Diagnostic: depth test with LiDAR depth (`z_lidar`) instead of SGBM, to measure how many
       false alarms come from stereo.
6. [ ] Ablations for the report: drop feature groups (epipolar, depth, flow, neighbours) one at a
       time; train on 2 / 5 / 10 sequences.
7. [ ] Stopped-lead-car test set (seq 16 is the only clean case) to back the "not a position
       prior" claim.

## Still from the proposal

8. [ ] D455: install, record handheld clips on campus (one of us walking ahead as the lead
       vehicle), label in CVAT, run the KITTI-trained pipeline unchanged.
9. [ ] 5-point essential matrix instead of F (K is known).
10. [ ] Kundu et al. (IROS 2009) flow-vector bound as a second baseline.
11. [ ] Trifocal transfer on KITTI braking/turning segments.
12. [ ] Final report and demo video. Ask for the page limits first.

## Done since the mid-term

- [x] Robust depth noise model, depth persistence, object vote (F1 0.633 -> 0.661, stereo labels).
- [x] CoTracker3 tracks through the same pipeline (`--tracker cotracker`).
- [x] LiDAR ground truth (`scripts/lidar_labels.py`, `--labels lidar`).
- [x] Learned classifier with and without geometric inputs (`scripts/learned.py`).
- [x] Position-prior check of the learned model.
