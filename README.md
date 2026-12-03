# MR Project: Moving Object Detection from Epipolar Violations

Team Mold Oonk: Navanshu Gupta, Satvik Shrivastava

We track feature points through a video from a moving camera, estimate the fundamental matrix F
from the static majority, and flag points that violate the epipolar constraint as moving. Two
extra pieces: separating real movers from bad tracks (mismatches), and catching the car in front,
which the epipolar test cannot see. Evaluated on KITTI tracking; handheld Intel RealSense D455
recordings on campus come after the mid-term.

## Status

Done for the mid-term:
- KITTI loading, OXTS poses and ground-truth labels (moving / static / mismatch / lead vehicle)
  for all 21 training sequences.
- Baseline: KLT tracking, MAGSAC++ F, Sampson distance, homography when the camera is stopped.
- Mover/mismatch split: persistence over 5 frames and spatial grouping.
- Depth-consistency test for the car in front (inverse depth from motion vs SGBM stereo).
- Evaluation: thresholds chosen on sequences 0-9, numbers reported on 10-20.
- Numpy simulation of the car-in-front theory and of the trifocal test.

Headline numbers (sequences 10-20): epipolar baseline P 0.61 / R 0.25 / F1 0.36; with
persistence, grouping and the depth test P 0.66 / R 0.61 / F1 0.63. The epipolar test finds no
lead-vehicle points below v_o/v_c = 0.9; the depth test alone finds 37-75%.

## Folder layout

```
MR_Project/
  README.md  viva.md  requirements.txt
  project_timeline.tex/.pdf    proposal
  mid_report.tex/.pdf          mid-term report
  src/
    kitti.py                   calibration, labels, OXTS, poses, images
    tracking.py                Shi-Tomasi + pyramidal KLT with forward-backward check
    geometry.py                MAGSAC++ F, Sampson, homography fallback, inverse depth from motion
    labels.py                  SGBM stereo, object speeds, per-point ground truth
  scripts/
    kitti_partial_download.py  pull only the training images out of the remote KITTI zips
    download_kitti_large.sh    plain full-zip download (images, LiDAR)
    process_sequence.py        tracking + F + stereo + labels per sequence -> cache
    evaluate.py                threshold selection, tables, PR curves -> results/
    make_figures.py            figures from results/ (called by evaluate.py)
    synthetic.py               simulation of the car-in-front theory
    view_sequence.py           interactive viewer
    speed_hist.py              object speed histogram (used to pick the GT thresholds)
  results/                     numbers and figures used in the report
  data/                        small KITTI files and Virtual KITTI 2 text GT (not in git)
  papers/                      open-access PDFs (not in git)
```

KITTI images and the processed cache live on the external SSD:
`/media/navanshu/crucial/MR_project/{kitti_tracking,cache}`. Set `KITTI_TRACKING` and `MR_CACHE`
if they are somewhere else.

## Setup

Ubuntu 24.04, Python 3.12.

```bash
uv venv .venv --python 3.12
source .venv/bin/activate
uv pip install -r requirements.txt
python -c "import cv2; print(cv2.__version__, hasattr(cv2, 'USAC_MAGSAC'))"
```

The last line should print the OpenCV version (we use 5.0; anything from 4.8 works) and `True`.

## Data

KITTI tracking (https://www.cvlibs.net/datasets/kitti/eval_tracking.php, CC BY-NC-SA 3.0). All
files are at `https://s3.eu-central-1.amazonaws.com/avg-kitti/<file>`.

| file | size | where it is |
|---|---|---|
| `devkit_tracking.zip` | 163 KB | `data/kitti_tracking/devkit` |
| `data_tracking_calib.zip` | 90 KB | `data/kitti_tracking/training/calib` |
| `data_tracking_label_2.zip` | 2.3 MB | `data/kitti_tracking/training/label_02` |
| `data_tracking_oxts.zip` | 8.4 MB | `data/kitti_tracking/training/oxts` |
| `data_tracking_image_2.zip` | 15.8 GB | SSD, training part only (left camera) |
| `data_tracking_image_3.zip` | 15.1 GB | SSD, training part only (right camera) |
| `data_tracking_velodyne.zip` | 36.8 GB | not downloaded (not needed) |

File formats worth knowing:
- `label_02/XXXX.txt`: one line per object per frame,
  `frame track_id type truncated occluded alpha x1 y1 x2 y2 h w l X Y Z rotation_y`. The location
  is the bottom centre of the 3D box in rectified camera coordinates (metres).
- `calib/XXXX.txt`: `P0..P3`, `R_rect`, `Tr_velo_cam`, `Tr_imu_velo`. No colons after `R_rect`
  and `Tr_...`, unlike the object benchmark.
- `oxts/XXXX.txt`: 30 GPS/IMU values per frame; index 8 (`vf`) is forward speed in m/s.
  Poses follow the KITTI raw devkit (Mercator scale from the first frame's latitude).

Good sequences to look at: 0005 and 0010 (car ahead at almost our speed, invisible to the
epipolar test), 0016 (car ahead that never moves, a negative example).

Other data, not used yet:
- Virtual KITTI 2 (https://europe.naverlabs.com/proxy-virtual-worlds-vkitti-2/): text GT with an
  `isMoving` flag is in `data/vkitti2`; RGB 7.0 GB and depth 7.6 GB only if needed.
- KITTI InstanceMotSeg (https://sites.google.com/view/instancemotseg/), moving/static instance
  labels on KITTI; could serve as an independent check on our labels.

## Reproducing the mid-term results

```bash
source .venv/bin/activate
# 1. training images only, straight out of the remote zips (~12.7 GB for both cameras)
python scripts/kitti_partial_download.py data_tracking_image_2 /media/navanshu/crucial/MR_project/kitti_tracking
python scripts/kitti_partial_download.py data_tracking_image_3 /media/navanshu/crucial/MR_project/kitti_tracking
# 2. tracking + F + stereo + ground truth for all 21 sequences (a few minutes with 10 workers)
python scripts/process_sequence.py --workers 10
# 3. evaluation: thresholds chosen on 0-9, numbers on 10-20 -> results/results.json + figures
python scripts/evaluate.py
# 4. simulation of the car-in-front theory -> results/synthetic_*.pdf
python scripts/synthetic.py
# 5. look at a sequence (d/space = next, a = previous, f = flow arrows, q = quit)
python scripts/view_sequence.py --seq 5
```

The viewer shows Sampson distance on top and the depth z-score below, with ground-truth boxes
(magenta: lead vehicle, orange: moving, grey: static). `--frame`, `--gap {1,2,4}`, `--tau` and
`--kappa` change the starting frame, frame gap and colour scale; `--save out.png` writes one frame.

## Remaining work and who does it

Deadlines are kept loose on purpose. A owns geometry and KITTI, B owns depth, simulation and
hardware; both review each other's code and write the final report.

A:
- [ ] Complete the sweeps over threshold, number of frames and ego speed; failure cases with
      example frames.
- [ ] Reimplement the flow-vector bound of Kundu et al. (IROS 2009) as a second baseline.
- [ ] Try the essential matrix (5-point, K is known) instead of F.

B:
- [x] Depth test: robust per-point stereo noise, persistence over 4 pairs, object vote
      (F1 0.633 -> 0.661; see AGENTS.md).
- [ ] Depth test: κ is still 6 vs the theoretical ~3; tune SGBM, combine several frame gaps.
- [ ] Trifocal transfer with the three estimated cameras on KITTI braking/turning segments.
- [ ] D455: install, record, extract, label (see below).

Both:
- [ ] Run the KITTI-tuned pipeline unchanged on the D455 clips and compare.
- [ ] Final report and demo video.
- Stretch: a learned reference (RigidMask), D455 IMU as a rotation prior.

## Hardware: Intel RealSense D455, handheld

- **Install.** Use the RealSense apt repo for Ubuntu 24.04 and install `librealsense2-utils`
  (gives `realsense-viewer`) and `librealsense2-dev`. Skip `librealsense2-dkms`: this machine runs
  a 7.x kernel and the module is unlikely to build; the RSUSB backend needs no kernel patch.
  Python: `pip install pyrealsense2` (cp312 wheel on PyPI).
  Guides: https://docs.ros.org/en/jazzy/p/librealsense2/doc/installation.html,
  https://iqr.cs.yale.edu/docs/computer-vision/intel-realsense.html
- **First test.** `realsense-viewer`: check RGB, depth and IMU; update firmware if asked.
- **Recording.** 848x480 at 30 fps, colour + depth, saved as `.bag` (viewer's record button or
  `config.enable_record_to_file`). Extract colour frames and depth aligned to colour with
  `rs.align(rs.stream.color)`; save depth as 16-bit PNG and the colour intrinsics with each clip.
- **Capture.** Lock exposure, walk steadily, keep the camera level. Clips: (i) walking along paths
  with people around, (ii) one of us walking ahead of the camera, slowing, stopping, speeding up
  (the lead-vehicle analogue), (iii) a few still-camera clips. Note roughly what happens in each.
- **Labels.** CVAT (local Docker or app.cvat.ai): a box track per moving person on keyframes,
  interpolate, export as MOT 1.1.

## Simulation directions

1. **Numpy simulation (done, `scripts/synthetic.py`).** Static points, a forward-moving camera
   with KITTI intrinsics and a lead vehicle at a chosen speed ratio. Checks Eq. 2 and the
   trifocal claim. Extend it as needed (turning, braking, handheld shake).
2. **Virtual KITTI 2.** Clones of 5 KITTI sequences with perfect depth and an `isMoving` flag:
   a clean check of the labelling and the depth test.
3. **CARLA (stretch only).** ~20 GB, 8 GB GPU, Ubuntu 24.04 not officially supported. Do not
   promise anything that depends on it.

## Reading list

Both:
- Hartley & Zisserman, *Multiple View Geometry*, 2nd ed.: Ch. 9 (epipolar geometry, F) and
  Ch. 11 (computing F, normalised 8-point, Sampson error).
- Kundu, Krishna, Sivaswamy, IROS 2009: the closest work (IEEE Xplore via the library).
- Fanani, Ochs, Mester, ECCV Workshops 2018: the car-in-front case solved with depth.
  `papers/Fanani2018_parallel_moving_objects_ECCVW.pdf`

A:
- H&Z Sec. 4.7 (RANSAC); MAGSAC++ (Barath et al., CVPR 2020) and the OpenCV USAC notes
  (https://opencv.org/?p=10070).
- KITTI devkit readme (`data/kitti_tracking/devkit/readme.txt`); Geiger et al., IJRR 2013
  (`papers/Geiger2013_KITTI_IJRR.pdf`).
- MODNet and InstanceMotSeg: how others built moving/static labels on KITTI
  (`papers/Siam2018_MODNet.pdf`, `papers/Mohamed2020_InstanceMotSeg.pdf`).
- Dey et al., ECCV 2012: multi-frame epipolar constraint.

B:
- H&Z Ch. 12 (triangulation), Ch. 15 (trifocal tensor, point transfer), Ch. 21 (cheirality).
- Hirschmuller, TPAMI 2008 (SGM) and the OpenCV `StereoSGBM` docs.
- Argyros et al. 1998: motion vs stereo depth consistency, the same idea as our depth test.
- RealSense Python examples (alignment, recording) and the D455 datasheet.
- Optional: Virtual KITTI 2 (`papers/Cabon2020_VirtualKITTI2.pdf`), RigidMask
  (`papers/Yang2021_RigidMask_CVPR.pdf`, code https://github.com/gengshan-y/rigidmask).

Useful tools: pykitti (https://github.com/utiasSTARS/pykitti) for OXTS-to-pose reference code,
the MAGSAC reference implementation (https://github.com/danini/magsac), CVAT MOT export docs
(https://docs.cvat.ai/docs/dataset_management/formats/format-mot/).
