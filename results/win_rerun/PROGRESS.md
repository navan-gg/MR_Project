# to_do.md progress (Windows machine, D:\MR_project) — work in progress

Nothing committed or pushed. Existing `results/` untouched; everything new is under
`results/win_rerun/` (set by `MR_RESULTS` in `env.sh` / `env.ps1`). Run logs: `D:\MR_project\runlogs\win_*.log`,
queue status: `D:\MR_project\runlogs\win_queue_status`.

## Setup
- Repo clone of ce6c992 in `D:\MR_project\repo`; `.venv` = Python 3.12, OpenCV 5.1.0, numpy 2.5.5,
  scikit-learn 1.9.1, torch 2.11 + CUDA 12.8 (RTX 3070 Ti 8 GB). Machine: 15.7 GB RAM, 16 threads.
- `. env.sh` (Git Bash) or `. .\env.ps1` (PowerShell) sets KITTI_TRACKING, MR_CACHE, MR_CACHE_CT,
  MR_COTRACKER, MR_RESULTS.

## Code changes (all opt-in; defaults reproduce the old behaviour)
| File | Change |
|---|---|
| scripts/evaluate.py, learned.py, make_figures.py | output folder from `MR_RESULTS` if set |
| scripts/learned.py | `--no-position` (drops m_x, m_y; writes learned_nopos.*; adds static-object flag rates) |
| scripts/evaluate.py | `--depth lidar` (item 5), `--model essential` (item 9), `--kundu` (item 10), `--trifocal` (item 11), `HISTORY` track summaries (item 2) |
| src/cotracker_tracks.py | `MR_COTRACKER_REFINE=1`: KLT refinement + forward-backward check (item 3) |
| new: scripts/essential.py | 5-point E residuals/depth from the cached tracks -> `cache_essential` |
| new: scripts/kundu.py | Kundu et al. flow-vector bound with OXTS poses -> `cache_kundu` |
| new: scripts/trifocal.py | three estimated cameras, transfer error -> `cache_trifocal`; `--analyse` per segment type |
| new: scripts/stopped_lead.py | stopped-car-ahead cases in all 21 sequences; `--score` learned models on them |
| new: scripts/learned_study.py | `--study ablation` (item 6), `--study history` (item 2) |

## Status (filled in as runs finish)
- **Reproduction, KLT + stereo labels: exact.** Every F1 in results/win_rerun/results.json equals
  results/results.json (best 0.661), same chosen tau/kappa. 33 min on this machine.
- **Reproduction, all other runs: exact.** KLT + LiDAR, CoTracker3 + stereo, CoTracker3 + LiDAR
  (evaluate, 653 numbers each) and learned.py with stereo and LiDAR labels (417 numbers each):
  every number in results/win_rerun/ equals the matching file in results/. Times: evaluate
  21-35 min, learned ~25 min each. So this machine (OpenCV 5.1, sklearn 1.9.1, Windows) gives
  the same results as Navanshu's, and the new numbers below are directly comparable.
- **Item 1, no-position learned model, stereo labels** (learned_nopos.json): KLT learned +
  geometry F1 0.777 (AP 0.836), stopped car in seq 16 flagged 0.4% of its points; learned without
  geometry 0.495. CoTracker3 learned + geometry 0.709. LiDAR-label run: interrupted (laptop went
  to sleep at 00:51 on 4 Dec, which killed the queue); KLT part had finished, F1 0.728, as in to_do.md.
- Quick evaluations (4 Dec, `evaluate.py --quick`: only the new methods plus 5 baselines, no
  figures; LiDAR labels, KLT, test 10-20). Baselines identical to results/lidar/results.json.

  | Method | P | R | F1 | AP | lead R <0.5 / 0.5-0.9 / 0.9-1.1 / >1.1 |
  |---|---|---|---|---|---|
  | Epipolar (2 frames), F | 0.578 | 0.228 | 0.327 | 0.270 | 0 / 0.001 / 0.096 / 0.062 |
  | Persistence (5) + grouping, F | 0.619 | 0.254 | 0.360 | 0.287 | 0 / 0.008 / 0.186 / 0.127 |
  | Headline (pers. + grouping + robust persistent depth + object vote), F | 0.643 | 0.571 | 0.605 | 0.455 | 0.114 / 0.242 / 0.676 / 0.543 |
  | **Item 9** Epipolar (2 frames), 5-point E | 0.615 | 0.261 | 0.367 | 0.286 | 0 / 0 / 0.131 / 0.173 |
  | **Item 9** Persistence (5) + grouping, E | 0.696 | 0.274 | 0.393 | 0.302 | 0 / 0 / 0.232 / 0.194 |
  | **Item 9** Headline, E | 0.642 | 0.628 | **0.635** | 0.460 | 0.416 / 0.360 / 0.718 / 0.677 |
  | **Item 10** Kundu: epipolar + FVB (OXTS, 2 frames) | 0.569 | 0.227 | 0.324 | 0.277 | 0 / 0 / 0.041 / 0.102 |
  | **Item 10** Kundu: epipolar + FVB (OXTS, gap 4) | 0.527 | 0.251 | 0.340 | 0.282 | 0 / 0 / 0.077 / 0.146 |
  | **Item 10** Kundu: persistence (5) + grouping | 0.518 | 0.269 | 0.354 | 0.278 | 0 / 0 / 0.127 / 0.187 |
  | **Item 11** Trifocal transfer (t, t+2, t+4) | 0.281 | 0.107 | 0.155 | 0.082 | 0 / 0 / 0.099 / 0.088 |
  | **Item 11** Trifocal transfer + grouping | 0.355 | 0.123 | 0.183 | 0.105 | 0 / 0.004 / 0.136 / 0.102 |
  | **Item 11** Trifocal + grouping + depth + vote | 0.587 | 0.496 | 0.538 | 0.343 | 0.399 / 0.359 / 0.714 / 0.641 |

  - Item 9: E (K known) lowers the static Sampson median on test from 0.0050 to 0.0033 px^2 and
    raises every row: headline F1 0.605 -> 0.635, epipolar 0.327 -> 0.367. Lead recall improves
    in every bin; below v_o/v_c 0.9 it comes from the depth test (the E-based depth scale).
    E used RANSAC + LMEDS refit (OpenCV 5.1's USAC returns no E), not MAGSAC++.
  - Item 10: the flow-vector bound does not beat plain epipolar + persistence (0.354 vs 0.360)
    and, like the epipolar test, gets nothing on the lead vehicle below v_o/v_c 0.9. Uses OXTS
    poses. Implemented from the method as we know it; still needs checking against the paper.
  - Item 11: the trifocal transfer with estimated cameras is weaker than the two-view test
    (F1 0.155) and lowers the headline when used in its place (0.538). Matches the simulation:
    a lead car gives a transfer error only when the speed ratio changes (see trifocal.json:
    above the static 95% quantile for 27% of lead points steady, 8% braking, 39% turning).
- **Item 5, LiDAR depth in the depth test** (diagnostic; `--depth lidar --quick`, LiDAR labels):
  headline F1 0.605 -> 0.571 (P 0.643 -> 0.556, R 0.571 -> 0.587, AP 0.455 -> 0.405); depth-only
  + vote 0.538 -> 0.506. Lead recall at v_o/v_c 0.9-1.1 rises 0.676 -> 0.769, below 0.9 it does
  not. So better depth alone does not fix the false alarms: the motion side (inverse depth from
  the tracks) and the noise model limit the test, not SGBM. Caveat: LiDAR depth is used with the
  stereo noise floor (sigma_d / (fx b)), no LiDAR-specific noise model, and only where a scan
  point projects near the track.
- Item 3 GPU part: KLT-refined CoTracker3 tracks done for all 21 sequences
  (`D:\MR_project\cache_cotracker_refined\tracks`). The 8 GB GPU ran out of memory on seq 6;
  `_model_split` now halves the queries only on an out-of-memory error (no effect when memory
  suffices). On 60 frames of seq 5 refinement cut the static oracle-Sampson median 0.043 -> 0.018
  px^2 but kept 37% fewer points per frame (759 -> 477).
- **Learned-model ablation** (`learned_study.py --study ablation`, LiDAR labels, KLT, no position;
  `lidar/learned_ablation.json`). Full model F1 0.728 / AP 0.786 (= `learned.py --no-position`).
  Drop epipolar 0.686 / 0.718, drop depth 0.455 / 0.521 (lead R at v_o/v_c 0.5-0.9 0.88 -> 0.56),
  drop flow 0.683 / 0.753, drop neighbourhood context 0.623 / 0.727 (P 0.81, R 0.51).
  Train on 5 sequences: F1 0.685 +- 0.007, AP 0.751 +- 0.012; on 2: F1 0.50 +- 0.19, AP 0.64 +- 0.02
  (sequences 2+3 pick a threshold ~0: P 0.17, R 0.96).
- **No-position learned model, LiDAR labels** (`learned.py --labels lidar --no-position`,
  `lidar/learned_nopos.json`): no geometry F1 0.452 AP 0.504 mism 0.10 static 0.5%; + geometry
  0.728 AP 0.786 mism 0.44 static 1.4%; lead R 0.61 / 0.88 / 0.89 / 0.92.
- **Stopped car ahead** (`stopped_lead.py --score`, `stopped_lead.json`): 22 cases (18 with the
  ego car moving). Points flagged on test-sequence cases: learned no geometry 7.9% with position,
  0.2% without; learned + geometry 4.2% with, 3.6% without. Most of the latter is seq 20 track 122
  (frames 766-836, ~6%), the car ahead in the worst false-alarm frames.
- **Failure cases** (`failure_cases.py`, `lidar/failure_cases.{json,png}`): see report Sec. 5.5.
- **Final report**: `MoldOonks-Final.tex/.pdf` (10 pages), code ZIP `D:\MR_project\MoldOonks-Code.zip`.
