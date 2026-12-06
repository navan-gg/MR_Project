# Moving Object Detection from Epipolar Violations

Mobile Robotics, final project. Team MoldOonks: Navanshu Gupta (2024102072), Satvik Shrivastava
(2024102029). Report: `MoldOonks-Final.pdf`.

We track points through a video from a moving camera, estimate the fundamental matrix F from the
static majority, and flag points that violate the epipolar constraint as moving. On top of that:
persistence and grouping to separate moving points from bad tracks, a depth-consistency test
(inverse depth from motion against stereo depth) for the car in front, which the epipolar test
cannot see, and a learned classifier on the geometric scores. Everything is evaluated on KITTI
tracking against LiDAR-based ground truth.

Thresholds and models are always chosen on sequences **0-9** and reported on **10-20**.

| Test sequences 10-20, LiDAR labels | F1 |
|---|---|
| Epipolar test, 2 frames | 0.327 |
| Full geometric pipeline (F) | 0.605 |
| Full geometric pipeline (essential matrix) | 0.635 |
| Learned classifier + geometric scores, no image position | 0.728 |

## Setup

Python 3.12. An NVIDIA GPU and PyTorch are only needed for the CoTracker3 tracks.

```bash
python -m venv .venv
source .venv/bin/activate            # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python -c "import cv2; print(cv2.__version__, hasattr(cv2, 'USAC_MAGSAC'))"   # should print True
```

For CoTracker3: `pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128`,
plus the [CoTracker](https://github.com/facebookresearch/co-tracker) code and its
`scaled_offline.pth` checkpoint in `$MR_COTRACKER/checkpoints/`.

Memory: an evaluation needs about 1.5 GB of RAM, the learned classifier about 10 GB.

## Data

KITTI tracking, training split only
([KITTI tracking](https://www.cvlibs.net/datasets/kitti/eval_tracking.php), CC BY-NC-SA 3.0).
Small files (calibration, labels, OXTS, ~11 MB):

```bash
mkdir -p data/kitti_tracking && cd data/kitti_tracking
for f in devkit_tracking data_tracking_calib data_tracking_label_2 data_tracking_oxts; do
  curl -O https://s3.eu-central-1.amazonaws.com/avg-kitti/$f.zip && unzip -q $f.zip && rm $f.zip
done
cd ../..
```

Images and LiDAR (~28 GB). The script pulls only the `training/` part out of the remote zips:

```bash
export KITTI_TRACKING=/path/to/kitti_tracking
python scripts/kitti_partial_download.py data_tracking_image_2  $KITTI_TRACKING
python scripts/kitti_partial_download.py data_tracking_image_3  $KITTI_TRACKING
python scripts/kitti_partial_download.py data_tracking_velodyne $KITTI_TRACKING
```

KITTI has no LiDAR scan for sequence 1, frames 177-180; those points are ignored.

Set these paths before running anything (the defaults are paths on our machine):

| Variable | Meaning |
|---|---|
| `KITTI_TRACKING` | KITTI folder with `training/image_02`, `image_03`, `velodyne` |
| `MR_CACHE` | per-sequence tables written by step 1 |
| `MR_CACHE_CT` | the same for CoTracker3 tracks (default `$MR_CACHE` + `_cotracker`) |
| `MR_COTRACKER` | CoTracker3 code and checkpoint |
| `MR_RESULTS` | output folder (default `results/`; use a new folder to compare with ours) |

On Windows PowerShell use `$env:KITTI_TRACKING = "D:\path"` and so on.

## Quick start: reproduce everything and look at it

Once the caches exist (steps 1-3 below), three commands recreate, check and show every result:

```bash
bash scripts/run_all.sh                       # every model and analysis -> results/local_rerun/ (several hours)
python scripts/show_results.py                # one page with every result -> results/local_rerun/index.html
python scripts/demo.py --seq 20 --frame 288   # one frame, every model next to the ground truth
```

`show_results.py` puts everything on one page: the reproduction check (each number in the report
next to the recomputed one), a table of all methods, the car-in-front table, the learned-model
ablation, all figures and demo frames. `python scripts/check_results.py` prints the same check in
the terminal; `--results <folder>` points either script at another results folder.

`run_all.sh` writes a log per step to `results/local_rerun/logs/` and skips steps that already
finished when rerun. `demo.py` shows the epipolar test, persistence + grouping, the full pipeline
with F and with the essential matrix, and the learned classifier on the same frame (green found,
red false alarm, blue missed); `d`/space next frame, `a` previous, `--save out.png` to write an
image, `--tracker cotracker` for CoTracker3 tracks.

## Running step by step

Run in this order.

| Step | Command | Report |
|---|---|---|
| 1. Tracking, F, stereo, labels | `python scripts/process_sequence.py --workers 10` | |
| 2. LiDAR ground truth | `python scripts/lidar_labels.py --workers 6` | |
| 3. CoTracker3 tracks (GPU) | `python scripts/process_sequence.py --tracker cotracker` then `python scripts/lidar_labels.py --tracker cotracker` | |
| 4. Geometric methods, KLT (~30 min) | `python scripts/evaluate.py --labels lidar` | Table 1 (a-j), Table 2, Fig. 1 |
| 5. Geometric methods, CoTracker3 | `python scripts/evaluate.py --tracker cotracker --labels lidar` | Table 1 (p) |
| 6. Learned classifier (~50 min) | `python scripts/learned.py --labels lidar` | Table 1 (l, m, q) |
| 7. Learned, no image position | `python scripts/learned.py --labels lidar --no-position` | Table 1 (n, o) |
| 8. Learned-model ablation | `python scripts/learned_study.py --study ablation` | Table 3 |
| 9. Failure cases (after step 4) | `python scripts/failure_cases.py` | Fig. 2 |
| 10. Stopped car ahead | `python scripts/stopped_lead.py --score` | Stopped car ahead |
| 11. Simulation | `python scripts/synthetic.py` | Appendix |
| 12. Object speed histogram | `python scripts/speed_hist.py` | Appendix Table A1 |

`learned.py` uses the thresholds chosen by `evaluate.py` for both trackers, so steps 3-5 must run
first. Without `--labels lidar`, steps 4-6 use the stereo (mid-term) labels instead.

Alternatives (each has a precompute step, then an evaluation):

| Method | Precompute | Evaluate |
|---|---|---|
| Essential matrix | `python scripts/essential.py --workers 8` | `python scripts/evaluate.py --labels lidar --model essential` |
| Flow-vector bound (Kundu et al.) | `python scripts/kundu.py --workers 8` | `python scripts/evaluate.py --labels lidar --kundu` |
| Three-view transfer | `python scripts/trifocal.py --workers 8` | `python scripts/evaluate.py --labels lidar --trifocal`, then `python scripts/trifocal.py --analyse` |
| LiDAR depth in the depth test | - | `python scripts/evaluate.py --labels lidar --depth lidar` |

`--quick` on an evaluation scores only the new methods and a few baselines, without figures.

## Checking the numbers

Paths are relative to `$MR_RESULTS`. All values should match exactly.

| Report | File | Expected |
|---|---|---|
| Table 1 (a) epipolar, 2 frames | `lidar/results.json` | F1 0.327 |
| Table 1 (j) full pipeline, F | `lidar/results.json` | F1 0.605, AP 0.455 |
| Table 1 (k) full pipeline, E | `lidar/essential/results.json` | F1 0.635, AP 0.460 |
| Table 1 (m) learned + geometry | `lidar/learned.json` | F1 0.784, AP 0.869 |
| Table 1 (o) learned + geometry, no position | `lidar/learned_nopos.json` | F1 0.728, AP 0.786 |
| Table 1 (p) CoTracker3, full pipeline | `lidar/cotracker/results.json` | F1 0.525 |
| Table 3 drop depth | `lidar/learned_ablation.json` | F1 0.455 |
| Kundu et al., persistence + grouping | `lidar/kundu/results.json` | F1 0.354 |
| LiDAR depth in the depth test | `lidar/depth_lidar/results.json` | F1 0.571 |

Our own outputs are in `results/lidar/` and `results/win_rerun/` (a full rerun on a second
machine, plus the alternatives).

## Viewer

```bash
python scripts/view_sequence.py --seq 5 --frame 120    # d/space next, a previous, f flow arrows, q quit
```

Top: Sampson distance; bottom: depth z-score; boxes: magenta lead vehicle, orange moving, grey
static. `--save out.png` writes one frame.

## Code

| Path | What it does |
|---|---|
| `src/kitti.py` | calibration, labels, OXTS poses, images |
| `src/tracking.py` | Shi-Tomasi corners and pyramidal KLT with a forward-backward check |
| `src/geometry.py` | Sampson distance, robust F and homography, inverse depth from motion |
| `src/labels.py`, `src/lidar_labels.py` | SGBM stereo, object speeds, stereo and LiDAR labels |
| `src/cotracker_tracks.py` | CoTracker3 tracks on the same corners as KLT |
| `scripts/process_sequence.py` | builds the per-sequence cache |
| `scripts/evaluate.py` | geometric methods, threshold selection on 0-9, tables and figures |
| `scripts/learned.py`, `learned_study.py` | learned classifier and its ablation |
| `scripts/essential.py`, `kundu.py`, `trifocal.py` | precompute for the alternatives |
| `scripts/failure_cases.py`, `stopped_lead.py` | failure analysis, stopped-car check |
| `scripts/synthetic.py`, `speed_hist.py`, `view_sequence.py` | simulation, speed histogram, viewer |

If OpenCV reports `!model.empty()` (sequences 7 and 20), that is a degenerate pair in USAC; the
code falls back to RANSAC on its own.
