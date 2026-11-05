# To-do and to-read

The split below follows the deliverables in the proposal (Section 7). Pick who is A and who is B.

- **A: geometry and KITTI.** Owns the two-view pipeline, labels and the KITTI evaluation.
- **B: depth, simulation and hardware.** Owns the synthetic simulator, the depth/trifocal cues,
  and everything D455.

Both of you review each other's code and both write the report. Keep one shared interface early:
a function that takes two (or three) frames plus tracks and returns, per track,
`{sampson, label in {static, moving, mismatch}, inv_depth_motion, inv_depth_stereo, ...}`.
Then A's evaluation and B's cues plug into the same thing.

## Before the mid-term

### Both (week 1)
- [ ] Set up the venv from README.md and run the OpenCV check.
- [ ] Read H&Z Ch. 9 (epipolar geometry, F) together and agree on notation and conventions
      (pixel vs normalised coordinates, which image is x vs x').
- [ ] Decide on storage: who downloads the KITTI images, and whether LiDAR is realistic (37 GB).
- [ ] Set up a git repo (keep `data/`, `.venv/`, `*.bag` out of it).

### A
- [ ] `src/kitti.py`: loader for images, `P2`/`P3`, `label_02`, OXTS (incl. `vf` speed).
- [ ] OXTS to poses (KITTI raw devkit convention: Mercator scale from first frame's latitude).
- [ ] Ground-truth labels: per-object world speed from boxes + OXTS poses; moving if above
      ~0.5 m/s; per-point label from 2D box + depth check. Save as one file per sequence.
- [ ] Tracking + F (MAGSAC++) + Sampson distance; stationary/rotation check (median flow).
- [ ] Viewer script: points coloured by Sampson distance, epipolar lines, GT boxes.
- [ ] Mover/mismatch split (persistence over a window + spatial grouping).
- [ ] First precision-recall curves vs threshold and number of frames on sequences 0-9.
- [ ] First look at the lead vehicle (epipolar-only): how much of it is missed.

### B
- [ ] Synthetic simulator (numpy): static points, forward-moving camera with KITTI `P2`,
      moving boxes with set velocities, pixel noise, a few % bad matches.
- [ ] Use it to sanity-check A's Sampson code and the chi-square threshold.
- [ ] Use it to check Eq. 2 (apparent inverse depth vs. v_o/v_c) and the trifocal claim.
- [ ] Install librealsense (utils only, no dkms) + pyrealsense2; get `realsense-viewer` working.
- [ ] Recording script: record `.bag`, extract colour + aligned 16-bit depth + intrinsics.
- [ ] First short campus recordings (walking, someone walking ahead, still camera).
- [ ] Run A's detector on them for qualitative results (screenshots/video for the mid-term).
- [ ] Start stereo depth on KITTI with `cv2.StereoSGBM` once `image_03` is available.

### Mid-term submission checklist (from the proposal)
- [ ] Data loading and ground-truth labelling for KITTI tracking
- [ ] Two-view detector: tracking, robust F, Sampson scoring, mover/mismatch split
- [ ] Initial precision-recall results on KITTI, including a first look at the lead vehicle
- [ ] Initial D455 recordings on campus with qualitative results

## After the mid-term

### A
- [ ] Full KITTI sweeps: threshold, number of frames / frame gap, ego-speed bins (held-out 10-20).
- [ ] Lead-vehicle table (Table 1): bin by v_o/v_c, report point counts, merge sparse bins.
- [ ] Kundu et al. flow-vector bound baseline.
- [ ] Oracle-F run (F from OXTS poses) as an upper bound.

### B
- [ ] Depth-consistency cue: inverse depth from motion vs stereo; scale from static inliers;
      cheirality check.
- [ ] Trifocal transfer from the three camera matrices; report where it helps (accel/turns).
- [ ] Label campus clips in CVAT (a few hundred frames, interpolated tracks, MOT export).
- [ ] Evaluate on campus data with the KITTI thresholds; compare with KITTI.

### Both
- [ ] Failure analysis with example frames, runtime numbers, final report, demo video.

## To read

H&Z = Hartley and Zisserman, *Multiple View Geometry in Computer Vision*, 2nd ed. (check the
library; the chapters below are the ones that matter).

### Both
- H&Z Ch. 9: Epipolar Geometry and the Fundamental Matrix.
- H&Z Ch. 11: Computation of the Fundamental Matrix (normalised 8-point, algebraic vs geometric
  error, the Sampson approximation).
- Kundu, Krishna, Sivaswamy, IROS 2009: the closest work (IEEE Xplore via the library;
  no free PDF found).
- Fanani, Ochs, Mester, ECCVW 2018: detects exactly the parallel-moving (car-in-front) case with
  depth verification. `papers/Fanani2018_parallel_moving_objects_ECCVW.pdf`

### A
- H&Z Ch. 4, Sec. 4.7: robust estimation and RANSAC.
- OpenCV USAC docs/blog (MAGSAC++ in `findFundamentalMat`).
- KITTI devkit readme: `data/kitti_tracking/devkit/readme.txt` (label format, calibration).
- Geiger et al., IJRR 2013: sensor setup, OXTS. `papers/Geiger2013_KITTI_IJRR.pdf`
- MODNet and InstanceMotSeg papers: how others built moving/static labels from KITTI boxes
  and odometry (useful for our GT script). `papers/Siam2018_MODNet.pdf`,
  `papers/Mohamed2020_InstanceMotSeg.pdf`
- Later: H&Z Ch. 15-16 for the trifocal tensor if helping B.

### B
- H&Z Ch. 12 (triangulation) and Ch. 21 (cheirality): for depth from motion and the
  "appears behind the camera" check.
- H&Z Ch. 15: The Trifocal Tensor (point transfer, Sec. 15.3).
- OpenCV `StereoSGBM` docs and Hirschmuller, TPAMI 2008 (SGM).
- Argyros et al., IROS 1996: motion vs stereo depth consistency for independent motion
  (same idea as our depth cue).
- RealSense: librealsense Python examples (alignment, recording), D455 datasheet.
- Virtual KITTI 2 paper: `papers/Cabon2020_VirtualKITTI2.pdf`
- Optional: RigidMask, `papers/Yang2021_RigidMask_CVPR.pdf` (how a learned method handles the
  same ambiguity).
