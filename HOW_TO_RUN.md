# How to run and reproduce our results

Team MoldOonks (Navanshu Gupta, Satvik Shrivastava). This file explains how to set up the code,
run every experiment in the final report (`MoldOonks-Final.pdf`), and check that you get the
same numbers.

All thresholds and models are chosen on KITTI tracking sequences **0-9** and reported on
**10-20**. Nothing is tuned on the test sequences.

The caches were built on Ubuntu 24.04 (RTX 5070). Starting from the same caches, every evaluation
and learned-model run was repeated on Windows 11 (RTX 3070 Ti, OpenCV 5.1, scikit-learn 1.9.1),
and every number matched exactly.

---

## 1. Requirements

| | Needed for | Notes |
|---|---|---|
| Python 3.12 | everything | |
| `pip install -r requirements.txt` | everything | numpy, scipy, OpenCV (>= 4.8; we used 5.0 / 5.1), matplotlib, pandas, tqdm, scikit-learn |
| ~16 GB RAM | learned classifier | an evaluation needs ~1.5 GB, `learned.py` / `learned_study.py` ~10 GB; run them one at a time |
| NVIDIA GPU + PyTorch (CUDA) | CoTracker3 tracks only | `pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128`, plus the CoTracker3 code and checkpoint |
| ~30 GB disk | KITTI images (~13 GB, training part), Velodyne scans (~15 GB, training part), caches (~2 GB) | |
| `pdflatex` | building the report (`pdflatex MoldOonks-Final.tex`, twice) | |

```bash
python -m venv .venv
source .venv/bin/activate            # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python -c "import cv2; print(cv2.__version__, hasattr(cv2, 'USAC_MAGSAC'))"   # should print True
```

---

## 2. Data (KITTI tracking, training split)

Small files (calibration, labels, OXTS, ~11 MB) can go in `data/kitti_tracking/`:

```bash
mkdir -p data/kitti_tracking && cd data/kitti_tracking
for f in devkit_tracking data_tracking_calib data_tracking_label_2 data_tracking_oxts; do
  curl -O https://s3.eu-central-1.amazonaws.com/avg-kitti/$f.zip && unzip -q $f.zip && rm $f.zip
done
cd ../..
```

Large files: only the `training/` part is needed. `kitti_partial_download.py` pulls just that
part out of the remote zips:

```bash
export KITTI_TRACKING=/path/to/kitti_tracking
python scripts/kitti_partial_download.py data_tracking_image_2   $KITTI_TRACKING   # left camera
python scripts/kitti_partial_download.py data_tracking_image_3   $KITTI_TRACKING   # right camera
python scripts/kitti_partial_download.py data_tracking_velodyne  $KITTI_TRACKING   # LiDAR (ground truth)
```

`src/kitti.py` looks for calibration, labels and OXTS under `$KITTI_TRACKING` first, then in
`data/kitti_tracking`. KITTI has no scan for sequence 1, frames 177-180; those points are ignored.

---

## 3. Environment variables

| Variable | Meaning | Default if unset |
|---|---|---|
| `KITTI_TRACKING` | KITTI folder (must contain `training/image_02`, `image_03`, `velodyne`) | `/media/navanshu/crucial/MR_project/kitti_tracking` |
| `MR_CACHE` | per-sequence tables written by step 1 | `/media/navanshu/crucial/MR_project/cache` |
| `MR_CACHE_CT` | cache for CoTracker3 tracks | `$MR_CACHE` + `_cotracker` |
| `MR_COTRACKER` | CoTracker3 code + checkpoint | `/media/navanshu/crucial/MR_project/co-tracker` |
| `MR_RESULTS` | where results are written | `results/` in the repo |

The defaults are the paths on Navanshu's machine, so **set these on any other machine**:

```bash
# Linux / macOS / Git Bash
export KITTI_TRACKING=/path/to/kitti_tracking
export MR_CACHE=/path/to/cache
export MR_RESULTS=$PWD/results/my_run       # optional: keeps our results/ untouched
```

```powershell
# Windows PowerShell
$env:KITTI_TRACKING = "D:\path\to\kitti_tracking"
$env:MR_CACHE       = "D:\path\to\cache"
$env:MR_RESULTS     = "$PWD\results\my_run"
```

Set `MR_RESULTS` to a new folder if you want to compare your numbers with the ones we committed.

---

## 4. Main pipeline (run in this order)

Times are from the Windows machine (16 threads, 15.7 GB RAM) where we measured them; "-" means
we did not time it there (the caches were built on the Ubuntu machine).

| Step | Command | Time | Output |
|---|---|---|---|
| 1. KLT tracking, F / homography, inverse depth, SGBM stereo, stereo labels | `python scripts/process_sequence.py --workers 10` | a few minutes (Ubuntu, 10 workers) | `$MR_CACHE/seqXXXX.npz` |
| 2. LiDAR ground truth (adds `*_lidar` columns) | `python scripts/lidar_labels.py --workers 6` | - | same cache files |
| 3. CoTracker3 tracks (GPU; needed by step 6) | `python scripts/process_sequence.py --tracker cotracker` then `python scripts/lidar_labels.py --tracker cotracker` | - | `$MR_CACHE_CT/seqXXXX.npz` |
| 4. Geometric methods, KLT: Table 1 (a-j), Table 2, Fig. 1 | `python scripts/evaluate.py --labels lidar` | 21-35 min | `$MR_RESULTS/lidar/results.json`, `pr_curves.pdf`, `lead_recall.pdf` |
| 5. Geometric methods, CoTracker3: Table 1 (p) | `python scripts/evaluate.py --tracker cotracker --labels lidar` | 21-35 min | `$MR_RESULTS/lidar/cotracker/results.json` |
| 6. Learned classifier, KLT and CoTracker3: Table 1 (l, m, q) | `python scripts/learned.py --labels lidar` | ~50 min | `$MR_RESULTS/lidar/learned.json` |
| 7. Learned classifier without image position: Table 1 (n, o), Table 2 last row | `python scripts/learned.py --labels lidar --no-position` | ~50 min | `$MR_RESULTS/lidar/learned_nopos.json` |
| 8. Ablation of the learned model: Table 3 | `python scripts/learned_study.py --study ablation` | ~50 min | `$MR_RESULTS/lidar/learned_ablation.json` |
| 9. Failure cases: Section 5.5, Fig. 2 (needs step 4) | `python scripts/failure_cases.py` | - | `$MR_RESULTS/lidar/failure_cases.json`, `.png` |
| 10. Stopped car ahead: Section 5.3 | `python scripts/stopped_lead.py --score` | ~40 min | `$MR_RESULTS/stopped_lead.json` |
| 11. Simulation: Appendix Fig. A1 | `python scripts/synthetic.py` | - | `results/synthetic_*.pdf`, `synthetic.npz` (always the repo's `results/`) |
| 12. Object speed histogram: Appendix Table A1 | `python scripts/speed_hist.py` | - | `results/speed_hist.json` (always the repo's `results/`) |

`learned.py` always trains on both KLT and CoTracker3 tracks and reads the thresholds that
`evaluate.py` chose for each, so steps 3-5 must run before it.

Stereo labels (mid-term ground truth, Appendix Table A3): run steps 4-6 without `--labels lidar`;
results go to `$MR_RESULTS/` instead of `$MR_RESULTS/lidar/`.

---

## 5. Alternatives and negative results (Sections 5.3-5.4)

Each needs a precompute step first (it writes its own cache next to `$MR_CACHE`), then an evaluation.
Add `--quick` to an evaluation to score only the new methods plus five baselines, without figures
(11-23 min instead of 21-35).

| Method | Precompute | Evaluate | Report |
|---|---|---|---|
| Essential matrix (5-point, K known) | `python scripts/essential.py --workers 8` | `python scripts/evaluate.py --labels lidar --model essential` | Table 1 (k), Table 2 |
| Flow-vector bound (Kundu et al. 2009) | `python scripts/kundu.py --workers 8` | `python scripts/evaluate.py --labels lidar --kundu` | Sec. 5.4, Table 2 |
| Three-view (trifocal) transfer | `python scripts/trifocal.py --workers 8` | `python scripts/evaluate.py --labels lidar --trifocal` | Sec. 5.4, Table 2 |
| Trifocal per-segment analysis (steady / braking / turning) | (after the line above) | `python scripts/trifocal.py --analyse` -> `trifocal.json` | Sec. 5.4 |
| LiDAR depth instead of SGBM in the depth test | - | `python scripts/evaluate.py --labels lidar --depth lidar` | Sec. 5.4 |
| CoTracker3 tracks | step 3 above | steps 5 and 6 above | Table 1 (p, q) |
| CoTracker3 tracks refined with KLT (not evaluated end to end) | step 3 with `MR_COTRACKER_REFINE=1` and a separate `MR_CACHE_CT` | step 5 | Future work |

Results of these runs go to subfolders of `$MR_RESULTS/lidar/` (`essential/`, `kundu/`,
`trifocal/`, `depth_lidar/`, `cotracker/`).

---

## 6. Check your numbers

Compare your output with these values (test sequences 10-20, KLT tracks, LiDAR labels). File
paths are relative to `$MR_RESULTS`. Every one of them should match to the last digit.

| Report | File | Key | Expected |
|---|---|---|---|
| Table 1 (a) epipolar, 2 frames | `lidar/results.json` | F1 | 0.327 (P 0.578, R 0.228, tau 1.26) |
| Table 1 (e) persistence + grouping | `lidar/results.json` | F1 | 0.360 |
| Table 1 (j) full pipeline, F | `lidar/results.json` | F1 / AP | 0.605 / 0.455 (tau 1.26, kappa 8) |
| Table 1 (k) full pipeline, E | `lidar/essential/results.json` | F1 / AP | 0.635 / 0.460 (kappa 6) |
| Table 1 (m) learned + geometry | `lidar/learned.json` | F1 / AP | 0.784 / 0.869 |
| Table 1 (o) learned + geometry, no position | `lidar/learned_nopos.json` | F1 / AP | 0.728 / 0.786 |
| Table 2 lead recall, full pipeline (F) | `lidar/results.json` | lead R per bin | 0.11 / 0.24 / 0.68 / 0.54 |
| Table 3 drop depth | `lidar/learned_ablation.json` | F1 | 0.455 |
| Sec. 5.4 Kundu, persistence + grouping | `lidar/kundu/results.json` | F1 | 0.354 |
| Sec. 5.4 trifocal / + grouping | `lidar/trifocal/results.json` | F1 | 0.155 / 0.183 |
| Sec. 5.4 LiDAR depth | `lidar/depth_lidar/results.json` | F1 | 0.571 |
| Table 1 (p) CoTracker3 full pipeline | `lidar/cotracker/results.json` | F1 | 0.525 |
| Sec. 5.5 false alarms | `lidar/failure_cases.json` | `fp_rate_static` | 0.0198 |

The numbers in the report come from `results/lidar/` (main runs) and `results/win_rerun/`
(rerun on the second machine plus all new experiments). `results/win_rerun/PROGRESS.md` records
how each of those files was produced.

---

## 7. Looking at the data

```bash
python scripts/view_sequence.py --seq 5 --frame 120      # d/space next, a previous, f flow arrows, q quit
python scripts/view_sequence.py --seq 5 --frame 120 --save out.png
```

Top panel: Sampson distance; bottom: depth z-score; boxes: magenta lead vehicle, orange moving,
grey static. `--gap {1,2,4}`, `--tau` and `--kappa` change the gap and colour scale.

---

## 8. Code map

| Path | What it does |
|---|---|
| `src/kitti.py` | calibration, labels, OXTS poses, images |
| `src/tracking.py` | Shi-Tomasi + pyramidal LK tracker with forward-backward check |
| `src/geometry.py` | Sampson distance, robust F / homography, F from poses, inverse depth from motion |
| `src/labels.py` | SGBM stereo, object speeds, stereo labels, lead vehicle |
| `src/lidar_labels.py` | LiDAR point labels |
| `src/cotracker_tracks.py` | CoTracker3 tracks on the same corners as KLT |
| `scripts/process_sequence.py` | step 1: builds the per-sequence cache |
| `scripts/evaluate.py` | all geometric methods, threshold selection on 0-9, tables and figures |
| `scripts/learned.py`, `learned_study.py` | learned classifier and its ablation |
| `scripts/essential.py`, `kundu.py`, `trifocal.py` | precompute for the alternatives |
| `scripts/failure_cases.py`, `stopped_lead.py` | failure analysis and stopped-car check |
| `scripts/synthetic.py`, `speed_hist.py`, `view_sequence.py` | simulation, speed histogram, viewer |

## Troubleshooting

- **`!model.empty()` from OpenCV** (seen on sequences 7 and 20): a degenerate pair in USAC; the
  code falls back to RANSAC automatically.
- **Out of memory in `learned.py`**: close other jobs; it needs ~10 GB.
- **CoTracker3 out of GPU memory** (8 GB cards): the query batch is split automatically.
- **Hangs with many workers on Linux after CUDA init**: the GPU step already runs in a spawned
  process; keep `--workers` for CPU steps only.
- **Different numbers**: check that `MR_CACHE` points to a cache built by step 1 with the current code
  and that the LiDAR step (2) has run before any `--labels lidar` evaluation.
