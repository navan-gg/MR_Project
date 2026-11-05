# MR Project: Moving Object Detection from Epipolar Violations

Team Mold Oonk: Navanshu Gupta, Satvik Shrivastava

- Proposal: `project_timeline.tex` / `project_timeline.pdf`
- Who does what and what to read: [TODO.md](TODO.md)
- Links to datasets, tools, papers: [RESOURCES.md](RESOURCES.md)

## Folder layout

```
MR_Project/
  project_timeline.tex/.pdf   proposal
  README.md  TODO.md  RESOURCES.md
  requirements.txt
  scripts/
    download_kitti_large.sh    images (and optionally LiDAR), run when you have disk space
  data/                        not for git
    kitti_tracking/
      devkit/                  official readme + matlab/python helpers
      training/{calib,label_02,oxts}   already downloaded
      training/{image_02,image_03}     from download_kitti_large.sh
    vkitti2/                   Virtual KITTI 2 text ground truth (poses, bboxes, isMoving)
  papers/                      open-access PDFs
```

Code that we write should go in `src/` (library code) and `scripts/` (things you run).
Keep `data/` out of git.

## Reproducing the mid-term results

Images live on the external SSD (`/media/navanshu/crucial/MR_project`). Set `KITTI_TRACKING` and
`MR_CACHE` if they are somewhere else.

```bash
source .venv/bin/activate
# 1. training images only, pulled straight out of the remote zips (~12.7 GB for both cameras)
python scripts/kitti_partial_download.py data_tracking_image_2 /media/navanshu/crucial/MR_project/kitti_tracking
python scripts/kitti_partial_download.py data_tracking_image_3 /media/navanshu/crucial/MR_project/kitti_tracking
# 2. tracking + F + stereo + ground truth for all 21 sequences (a few minutes with 10 workers)
python scripts/process_sequence.py --workers 10
# 3. evaluation: thresholds tuned on 0-9, numbers on 10-20 -> results/results.json + figures
python scripts/evaluate.py
# 4. simulation of the car-in-front theory -> results/synthetic_*.pdf
python scripts/synthetic.py
# 5. look at a sequence (d/space = next, a = previous, q = quit)
python scripts/view_sequence.py --seq 5
```

Code: `src/kitti.py` (loading, OXTS poses), `src/tracking.py` (KLT), `src/geometry.py`
(MAGSAC++ F, Sampson, homography fallback, inverse depth from motion), `src/labels.py`
(stereo depth, object speeds, point labels). Report: `mid_report.tex`.

## 1. Environment (both of you, day 1)

Ubuntu 24.04, Python 3.12. Use a virtual environment; there's no numpy/OpenCV installed system-wide.

```bash
cd ~/Documents/projects/MR_Project
uv venv .venv --python 3.12
source .venv/bin/activate
uv pip install -r requirements.txt
python -c "import cv2; print(cv2.__version__, hasattr(cv2, 'USAC_MAGSAC'))"
```

The last line should print an OpenCV 4.x version and `True`. `cv2.USAC_MAGSAC` is OpenCV's MAGSAC++,
which is what the proposal says we use for estimating F.

## 2. KITTI tracking data

Already in `data/kitti_tracking/training/`:
- `label_02/0000.txt ... 0020.txt`: one line per object per frame:
  `frame track_id type truncated occluded alpha x1 y1 x2 y2 h w l X Y Z rotation_y`
  (box location is the bottom centre of the 3D box in rectified camera coordinates, metres).
- `calib/0000.txt ...`: `P0..P3`, `R_rect`, `Tr_velo_cam`, `Tr_imu_velo`
  (note: no colons after `R_rect` and `Tr_...`, unlike the object benchmark).
- `oxts/0000.txt ...`: one line per frame, 30 GPS/IMU values. Column 9 (`vf`, 0-based index 8)
  is forward velocity in m/s, which directly gives the ego-speed bins.

Still needed (large):
- Left images `image_02`: 15.8 GB (enough for all two-view mid-term work).
- Right images `image_03`: 15.1 GB (needed for stereo depth, i.e. the car-in-front cue).
- Velodyne: 36.8 GB (only for LiDAR-based mismatch labels; see the storage note below).

This laptop has ~35 GB free, so put these on an external drive or the other teammate's machine:

```bash
bash scripts/download_kitti_large.sh /path/to/big/disk left
```

**Storage note.** The proposal mentions LiDAR for mismatch labels. If 37 GB of Velodyne is not
practical, use stereo depth (SGBM on image_02/03) for the same check and change one sentence in
the Datasets section. Decide this early.

## 3. First week: get something on screen

Goal: by the end of week 1, run a script on one KITTI sequence that shows tracked points coloured
by Sampson distance, with epipolar lines drawn for a few points.

1. Loader (`src/kitti.py`): read images, `P2`, labels, OXTS for one sequence.
2. Tracks (`src/tracking.py`): `cv2.goodFeaturesToTrack` on a grid + `cv2.calcOpticalFlowPyrLK`,
   forward-backward check.
3. Geometry (`src/geometry.py`):
   `F, mask = cv2.findFundamentalMat(p1, p2, cv2.USAC_MAGSAC, 1.0, 0.999, 10000)`,
   Sampson distance as in the proposal (Eq. 1), `cv2.computeCorrespondEpilines` for drawing.
4. Viewer (`scripts/view_sequence.py`): OpenCV window, step frames with a key, colour points
   green to red by Sampson distance, overlay the 2D boxes from `label_02`.

Where to start: a rough scan of `label_02` + OXTS (car/van/truck less than 2 m to the side,
under 40 m ahead, heading our way, and moving at more than 0.5 m/s, with its speed estimated as
ego `vf` plus the change in its depth) gives these counts of moving lead-vehicle object-frames:

| seq | moving lead frames | median ego speed (m/s) | median v_o/v_c |
|---|---|---|---|
| 0005 | 295 | 12.3 | 0.97 |
| 0010 | 292 | 13.9 | 1.02 |
| 0011 | 283 | 6.2 | 0.95 |
| 0020 | 516 | 8.6 | 0.86 |
| 0018 | 480 | 4.9 | 0.74 |
| 0008 | 149 | 11.7 | 1.11 |
| 0009 | 147 | 7.1 | 0.69 |
| 0003 | 127 | 11.4 | 1.27 |
| 0004 | 35 | 9.7 | 1.37 |

Sequences 0005 and 0010 (car ahead at almost exactly our speed) are the best first test: that car
should look static to the epipolar test. Sequence 0016 has a car ahead that never moves, which is a
useful negative example. Across all sequences, the four speed-ratio bins of Table 1 get roughly
170 (<0.5), 790 (0.5-0.9), 670 (0.9-1.1) and 640 (>1.1) object-frames, so the table is feasible.
These numbers ignore ego rotation and are only a guide; the real GT script should use full poses.
Look at the car in front: its points should stay green, which is the whole point of the project.

## 4. Directions: simulation

In order of value for effort:

1. **Synthetic scenes in numpy (do this, it is cheap).** Random static 3D points, a forward-moving
   camera with KITTI intrinsics, and a box of points moving with chosen velocity. Add pixel noise
   and a few percent wrong matches. Because you control everything, it gives:
   - a check that the chi-square threshold on Sampson distance behaves as expected;
   - a direct test of Eq. 2 (inverse depth vs. speed ratio) for any $v_o/v_c$, including bins
     that KITTI barely covers;
   - a test of the trifocal claim (blind at constant velocity, useful under braking or turning).
   This feeds the lead-vehicle analysis directly and costs a day or two.
2. **Virtual KITTI 2.** Photorealistic clones of 5 KITTI tracking sequences with perfect depth,
   stereo, per-frame camera extrinsics and an `isMoving` flag per object (text GT already in
   `data/vkitti2`). Good for checking the labelling pipeline and the depth cue with clean depth.
   RGB is 7 GB and depth 7.6 GB, so only fetch them if needed.
3. **CARLA (stretch only).** Full control of a lead car's speed, but ~20 GB, an 8 GB GPU, and
   Ubuntu 24.04 is not officially supported. Do not promise anything that depends on it.

## 5. Directions: hardware (Intel RealSense D455, handheld)

- **Install.** Ubuntu 24.04 is supported by the RealSense apt repo. Install `librealsense2-utils`
  (gives `realsense-viewer`) and skip `librealsense2-dkms`: this machine runs a 7.x kernel and the
  DKMS module is unlikely to build; the apt packages use the RSUSB backend, which needs no kernel
  patch. Python: `pyrealsense2` has a cp312 wheel on PyPI (already in requirements.txt).
- **First test.** `realsense-viewer`, check RGB + depth + IMU, update firmware if it asks.
- **Recording.** 848x480 at 30 fps, colour + depth. Record `.bag` files (viewer's record button or
  `config.enable_record_to_file`). Later, extract colour frames and depth aligned to colour with
  `rs.align(rs.stream.color)`, saving depth as 16-bit PNG (not 8-bit, which loses depth).
  Save the colour intrinsics from the stream profile with each recording.
- **Capture tips.** Lock exposure outdoors to reduce motion blur, walk steadily, keep the camera
  level. The D455 RGB sensor is global shutter, which helps.
- **Clips.** (i) walking along paths with people around, (ii) following clips with one teammate
  walking ahead, slowing, stopping, speeding up, (iii) a few still-camera clips. Write down for
  each clip roughly what happens; it helps when labelling.
- **Labels.** CVAT (local Docker or app.cvat.ai). Draw a box track per moving person on keyframes,
  let CVAT interpolate, export as MOT 1.1.
- **Stretch.** Use the D455 IMU gyro as a rotation prior for F estimation.
