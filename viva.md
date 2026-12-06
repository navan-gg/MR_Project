# Viva preparation

Everything we did, explained from zero, with the numbers from the final report
(`MoldOonks-Final.pdf`). Unless stated otherwise: KITTI tracking, **test sequences 10-20**, **LiDAR
labels**, **KLT tracks**, thresholds chosen on sequences 0-9.

How to use this file:
- Part 1: the pitch (learn it by heart).
- Parts 2-3: theory and our method.
- Parts 4-6: data, results and what did not work, with the reason for each.
- Part 7: limitations (say them before they ask).
- Part 8: likely questions with short answers.
- Part 9: the code, in case they ask you to show something.
- Part 10: cheat sheet for the last five minutes.

---

## Part 1. The project in one minute

> A camera on a moving car sees two kinds of motion: motion caused by its own movement through a
> static world, and objects that move by themselves. Static points obey one geometric rule
> between two frames, the **epipolar constraint**. We estimate that rule (the fundamental matrix
> F) robustly from the majority of points and flag points that break it as moving. This is the
> textbook test, but it has a **blind set**: anything that moves inside its own epipolar plane
> looks exactly like a static point at a different depth. For a car driving forward, that blind
> set contains the **car directly in front**, the object that matters most. On KITTI, the
> epipolar test finds *none* of the lead vehicle when it drives slower than 0.9 times our speed.
> We catch it with a **depth-consistency test**: compare the inverse depth implied by the motion
> with the depth measured by stereo. The full geometric pipeline nearly doubles F1 (0.33 to
> 0.61; 0.64 with the essential matrix). A gradient-boosted classifier on top of the geometric
> scores reaches 0.73 without image position. We also measured four alternatives that did not
> help, and why.

If they cut you off, three sentences:
1. Static points obey the epipolar constraint; violators are moving or mistracked.
2. The car in front moves along its epipolar line, so it looks static at a wrong depth. No
   threshold and no number of frames fixes this while speeds are constant.
3. Measured depth breaks the ambiguity, so we compare depth from motion with stereo depth.

Headline numbers:

| | F1 |
|---|---|
| Epipolar test, 2 frames | 0.327 |
| Full geometric pipeline (F) | 0.605 |
| Full geometric pipeline (essential matrix) | **0.635** |
| Learned + geometry, no image position | **0.728** |
| Learned + geometry, with position | 0.784 |

Lead vehicle: the epipolar test finds 0% below $v_o/v_c = 0.9$. The depth test recovers 36-71%
of lead points and detects 90% of lead vehicles near matched speed.

---

## Part 2. Theory from zero

### 2.1 Pinhole camera

A 3D point $(X,Y,Z)$ in camera coordinates lands at

$$u = f\frac{X}{Z} + c_x,\qquad v = f\frac{Y}{Z} + c_y .$$

- $f$ is the focal length in pixels (KITTI ≈ 721.5 px), and $(c_x,c_y)$ is the principal point.
- **The division by Z loses depth**: every point on one ray lands on the same pixel.
- In matrix form, $\mathbf{x}\simeq K\mathbf{X}$ with $K = \begin{pmatrix}f&0&c_x\\0&f&c_y\\0&0&1\end{pmatrix}$.
- Homogeneous coordinates $(u,v,1)$ are equal up to scale, so the projection becomes linear.
- $K^{-1}\mathbf{x}$ is the viewing ray of the pixel (normalised coordinates).

### 2.2 Epipolar geometry

Take two camera centres $C_1$, $C_2$ and a static point $P$.
- They form a plane, the **epipolar plane**.
- Knowing only $\mathbf{x}_1$, $P$ lies somewhere on a ray, and that ray projects into image 2
  as a line: the **epipolar line**.

> The match of a static point lies on its epipolar line. Depth decides *where* on the line,
> never *off* it.

- The **epipole** is the image of the other camera centre, and all epipolar lines pass through it.
- When driving forward, the epipole is the **focus of expansion (FOE)**, near the image centre.
  Static points stream radially out of it, so the epipolar lines are rays from the FOE.

### 2.3 Essential and fundamental matrices

Write the motion as $\mathbf{X}_2 = R\mathbf{X}_1 + \mathbf{t}$.
- $\mathbf{X}_2$, $\mathbf{t}$ and $R\mathbf{X}_1$ are coplanar, so their triple product is zero:
  $\mathbf{X}_2^\top[\mathbf{t}]_\times R\,\mathbf{X}_1 = 0$.
- **E** $= [\mathbf{t}]_\times R$ acts on rays. It has 5 DoF: 3 for rotation and 2 for the
  direction of t, because the scale of t is lost.
- **F** $= K^{-\top}EK^{-1}$ acts on pixels: $\mathbf{x}_2^\top F\mathbf{x}_1 = 0$. It has 7 DoF:
  9 entries, minus scale, minus the rank-2 condition.
- $F\mathbf{x}_1$ is the epipolar line in image 2, and $F\mathbf{e}_1 = 0$.
- F is rank 2 because $[\mathbf{t}]_\times$ is rank 2.
- One match gives one equation, so 8 matches give F linearly, or 7 with det F = 0.
- E needs 5 matches (**Nistér's five-point solver**).

### 2.4 Robust estimation

Moving points and bad tracks are outliers, and least squares would be dragged by them.

- **Normalised 8-point.** Shift and scale the points to mean 0 and mean distance √2, solve by
  SVD, then force rank 2. Without normalisation, pixel values near 1000 make the system
  ill-conditioned.
- **RANSAC.** Repeatedly fit to a random minimal sample and keep the model most points agree
  with. This only works if **static points are the majority**.
- **MAGSAC++** (ours, `cv2.USAC_MAGSAC`, 1 px). Instead of one hard inlier threshold, it
  marginalises over a range of noise scales and weights points by their inlier likelihood. The
  result is less sensitive to the threshold and more accurate. We then refit with the normalised
  8-point algorithm on the inliers.
- **Essential matrix (post-mid).** Five-point solver in RANSAC (1 px), then an LMedS refit on
  the inliers. OpenCV 5.1's USAC returned no E on our data, which is why we didn't use MAGSAC++
  for it. We then score Sampson under $F_E = K^{-\top}EK^{-1}$.

### 2.5 Sampson distance and the χ² threshold

The algebraic error $\mathbf{x}_2^\top F\mathbf{x}_1$ has no units and depends on position.

The **Sampson distance** is the first-order approximation of the geometric (reprojection) error:

$$d_S = \frac{(\mathbf{x}_2^\top F\mathbf{x}_1)^2}{(F\mathbf{x}_1)_1^2+(F\mathbf{x}_1)_2^2+(F^\top\mathbf{x}_2)_1^2+(F^\top\mathbf{x}_2)_2^2}\ [\text{px}^2]$$

It is roughly the squared distance to the epipolar line, shared between the two images.

**Threshold from theory.** Assume Gaussian pixel noise σ.
- One constraint means $d_S/\sigma^2 \sim \chi^2_1$, whose 95% point is 3.84.
- So τ = 3.84σ² = **0.96 px²** for σ = 0.5 px.
- The F1-optimal threshold on sequences 0-9 was **τ = 1.26 px²**, close to theory.
- Larger gaps need larger τ (gap 2: 5.0, gap 4: 25), because tracking error accumulates.

### 2.6 Degenerate case: the camera barely moves

- If t = 0 then E = 0, and the constraint says nothing.
- Every static point then follows one homography, $H = KRK^{-1}$.
- **Our rule:** if the median flow is below 0.5 px, fit H with MAGSAC++ and use the transfer
  error $\|H\mathbf{x}_1-\mathbf{x}_2\|^2$.
- This is the *easiest* case. H pins each point to one position, not to a line, so every mover
  shows up: recall is 0.73 with the ego car stopped.
- The proper model selector is Torr's **GRIC**; we only use the flow check. Our failure analysis
  shows this switch is a real weakness (Part 5.7).

### 2.7 The blind set: motion inside the epipolar plane

The test only checks that a point stays *on* its line, so motion *along* the line is invisible.
- When driving forward, the lines are rays from the FOE, so anything moving parallel to our
  direction of travel moves radially and stays on its line.
- That includes:
  - the **lead car**,
  - cars in other lanes, going the same or the opposite way,
  - pedestrians on the pavement.
- So the blind set is most of the traffic, not a corner case.
- This is why epipolar recall is 0.73 when stopped but **0.04 at 5-10 m/s** (Appendix Table A2).

### 2.8 Why the car in front looks static (Eq. 2): derivation

Set-up: we drive at $v_c$; a car at depth Z and lateral offset X drives at $v_o$ in our direction.
Its image position is $u = fX/Z$.

1. The gap closes at $v_c - v_o$, so the car's image moves at $\dot u = u(v_c-v_o)/Z$.
2. A static point on the same ray at depth $\hat Z$ closes at $v_c$, so it moves at $\dot u = u\,v_c/\hat Z$.
3. Setting the two equal gives

$$\boxed{\frac{1}{\hat Z} = \frac{1}{Z}\Bigl(1-\frac{v_o}{v_c}\Bigr)}$$

| Car ahead | $v_o/v_c$ | Looks like a static point... |
|---|---|---|
| parked | 0 | at its true depth (correct: it *is* static) |
| half our speed | 0.5 | twice as far away |
| same speed | 1 | at infinity (like the moon following you) |
| faster | > 1 | behind the camera (negative inverse depth) |
| oncoming | < 0 | closer than it is |

In all cases the Sampson distance stays at noise level. The simulation confirms this: Sampson
stays at noise for every ratio, and the measured inverse-depth ratio follows $1-v_o/v_c$ to
within 0.01 (Appendix Fig. A1).

### 2.9 Why more frames don't help (the phantom argument)

Scale the car's coordinates by $k = v_c/(v_c-v_o)$ to get a phantom static point. Its image at
every time t is

$$\frac{fkX}{kZ_0 - v_c t} = \frac{fkX}{k(Z_0-(v_c-v_o)t)} = \frac{fX}{Z_0-(v_c-v_o)t},$$

which is identical to the car's image.
- So for *any number of frames*, the track is that of a static point.
- The trifocal tensor and bundle adjustment cannot separate them from images alone.
- Only a **change** in relative speed (braking, accelerating, turning) breaks the phantom, and
  only weakly. In simulation, the three-view transfer error rises from noise to about 1.6 px at
  realistic braking.
- **Conclusion:** with one camera and constant speeds, the lead car is unobservable, so you need
  metric information.
  - Measured depth: stereo or LiDAR (what we use).
  - A depth prior: Kundu's bound, a ground plane (the phantom would sit below the road), object
    size, or CNN depth.

### 2.10 Depth-consistency test

**Step 1. Inverse depth from motion.**
- From F (or E), get R and the unit translation **t**.
- For a static point, $\mathbf{x}_2 \simeq K(RK^{-1}\tilde{\mathbf{x}}_1 + \rho\,\mathbf{t})$.
- This gives two equations and one unknown, so ρ comes from linear least squares, along with its
  standard error $\sigma_\rho$ for 0.5 px tracking noise.

Why **inverse** depth:
- It is finite at infinity (the matched-speed lead car has ρ = 0).
- It is negative for a car pulling away, so there is no special case.
- Stereo noise is constant in inverse depth: $Z = fb/d$, so $1/Z = d/(fb)$, and a disparity error
  of 0.5 px is $0.5/(721.5\cdot0.54) ≈ 0.0013$ m⁻¹ at every depth.

**Step 2. Scale.** Monocular t has no length, but for static points $\rho Z = |\mathbf t|$. So
$s = \mathrm{median}(\rho_i Z_i^{stereo})$ over static inliers with Z < 40 m (SGBM stereo).

**Step 3. z-score:**

$$|z_i| = \frac{|\rho_i/s - 1/Z^s_i|}{\sqrt{(\sigma_{\rho,i}/s)^2+\sigma_{d,i}^2}},\qquad \sigma_{d,i} = \frac{\sqrt{0.5^2+\delta_i^2}}{fb}$$

- Flag the point when $|z_i| > \kappa$.
- We use frames (t, t+4), because more baseline means more parallax. That matters near the FOE,
  which is exactly where the lead car is.

**Expected signal for the lead car.** The gap is $(v_o/v_c)/Z$.
- A car at 15 m at half our speed gives 0.033 m⁻¹, about 25 times the stereo noise.
- It gets hard when the car is slow relative to us, far away, or near the FOE (small $\dot u$,
  large $\sigma_\rho$).

### 2.11 Movers versus mismatches

A violation means "moving **or** a wrong track". Two cues separate them:

- **Persistence.** A bad track jumps once, while a mover violates every pair. Over N = 5 frames we
  take the 40% quantile of the 4 consecutive residuals, so at least 3 of the 4 must exceed τ.
- **Spatial grouping.** Link flagged points that are within **30 px** of each other and whose flow
  differs by less than **2 px**. Drop groups smaller than **3**. A real object is a coherent
  group; a mismatch is alone.

### 2.12 Tracking

**KLT (main tracker):**
- **Shi-Tomasi corners**: the smaller eigenvalue of the structure tensor. Corners avoid the
  aperture problem. They sit on an 8x4 grid, at most 1500.
- **Pyramidal Lucas-Kanade**: 21x21 window, 3 levels, brightness constancy, least squares.
- **Forward-backward check**: track forward and back, and drop the track if it misses by more than
  1 px.
- New corners are added every frame.

**CoTracker3** is a transformer point tracker that tracks many points jointly through a clip.
- It runs offline on 24-frame clips every 8 frames, and tracks are carried across clips.
- It uses the same Shi-Tomasi corners and budget as KLT.

### 2.13 Gradient-boosted trees (for the learned classifier)

- We fit a sequence of small decision trees, each to the gradient of the log-loss of the current
  ensemble (Friedman 2001).
- The **histogram** variant (scikit-learn `HistGradientBoostingClassifier`) bins features into
  255 bins, which makes it fast on millions of rows.
- Settings: 300 iterations, 63 leaves, at least 200 samples per leaf, learning rate 0.1.
- **Why trees:**
  - tabular inputs with very different scales (px², m⁻¹, m/s);
  - NaNs handled natively (no stereo, track too short);
  - non-linear interactions (e.g. depth z-score matters only when ego speed is high);
  - no GPU needed.

---

## Part 3. The full pipeline

`scripts/process_sequence.py`, per frame t:
1. KLT tracking.
2. For gaps Δ ∈ {1, 2, 4}: MAGSAC++ F plus an 8-point refit, or a homography if the median flow
   is below 0.5 px. Store the Sampson distance per point.
3. R, t from F, then ρ and $\sigma_\rho$ per point, and the metric scale from stereo.
4. SGBM stereo: 128 disparities, block 5, P1 = 8·bs², P2 = 32·bs².
   - The 5x5 window gives the disparity spread δ.
   - A point gets no depth if fewer than 20 of the 25 window values are valid.
5. Ground truth per point (Part 4).

`scripts/evaluate.py`:
- **(a-c) Epipolar test**: $d_S > \tau$ at gap 1, 2 or 4.
- **(d) Persistence** over 5 frames.
- **(e) Persistence + grouping**.
- **(f) Depth test only** (+ grouping), with the mid-term noise model (0.5 px disparity only).
- **(g) (e) OR depth**, mid-term noise model.
- **(h) Robust depth**: the disparity spread δ goes into $\sigma_d$, and points with holes in
  the window get no depth.
- **(i) + depth persistence**: 40% quantile of |z| over frames t-3..t (causal).
- **(j) Full pipeline = (i) + object vote.**
  - Points are linked by image distance (30 px), flow (2 px) and stereo inverse depth (within 3σ)
    into segments.
  - A segment with at least 50% flagged points is flagged whole.
  - This is "add" mode only; a "majority" mode that also clears flags was worse on 0-9.
- **(k) The same with the essential matrix.**

τ and κ are chosen for the best F1 on 0-9: τ is searched on a log grid, and κ ∈ {2, 3, 4, 6, 8, 12,
16}. Nothing else is tuned.

`scripts/learned.py`, the learned classifier:
- **Inputs:** per point, from frames t-4..t+4 of its track.
- **Without geometry (31 inputs):**
  - image position;
  - flow over the window;
  - stereo inverse depth and its spread;
  - ego speed and track age;
  - the same quantities relative to the median of the 8 nearest image neighbours.
- **With geometry (56 inputs):** adds the Sampson distances over gaps and frames, the depth
  z-scores, the frame-level F fit, and their neighbourhood context.
- **No-position variants:** drop $m_x$, $m_y$ (54 inputs with geometry). This is our main learned
  result.
- **Training:** on sequences 0-9.
- **Threshold:** maximises F1 of **5-fold out-of-fold predictions split by sequence**, so no test
  data is used and no sequence appears in both train and validation.
- **Reporting:** on 10-20.

---

## Part 4. Data, ground truth, evaluation protocol

**KITTI tracking:**
- 21 training sequences, 8008 frames, Karlsruhe.
- Stereo pair (baseline 0.54 m), Velodyne LiDAR, OXTS GPS/IMU.
- Hand-labelled 3D boxes with track IDs.

**Is an object moving?**
- Put every box in the world frame with the OXTS poses.
- Its speed is a line fit over ±3 frames.
- From the speed histogram (Appendix Table A1), parked cars sit below 0.5 m/s (box noise).
- So: static < 0.5 m/s, moving > 0.75 m/s, and the band in between is **ignored**.

**Is a point moving? (LiDAR labels, the final ground truth)**
- Project every Velodyne point into the left colour image.
- Label each LiDAR point moving, ambiguous or static by 3D-box containment.
- Assign each tracked point from the LiDAR points within 5 px:
  - **moving** if at least half are moving;
  - **static** if none is moving or ambiguous;
  - ignored otherwise.
- Where the LiDAR doesn't reach (top third of the image), points inside a moving box are ignored
  and all others are static.
- KITTI has no scan for seq 1 frames 177-180, so those points are ignored.

**Why LiDAR instead of stereo labels?**
- The mid-term labels used SGBM depth to decide whether a point is inside the box.
- The depth test also uses SGBM, so errors were shared and flattered the depth test:
  - best geometric F1 0.661 with stereo labels vs 0.605 with LiDAR labels;
  - learned + geometry 0.809 vs 0.784 (Appendix Table A3).
- So all main numbers use LiDAR labels.

**Mismatch labels:**
- A static point is a mismatch if its Sampson distance under the **OXTS-based F** is above 4 px²
  (2 px).
- Only in frames where that F fits the static scene (median below 0.05 px²), which covers 75% of
  test points.
- 11.8 k labelled mismatches on test.

**Lead vehicle:**
- A moving car, van or truck less than 2 m to the side, 0-40 m ahead, heading within 20° of the
  camera axis.
- $v_o/v_c$ uses its velocity along our direction of travel; only frames with ego speed above
  1 m/s.

**Protocol:**
- Every method is scored on the same points: tracks that survive 5 frames, minus ignored points.
- 2.62 M points on 0-9; **3.31 M on 10-20** (5.9% moving, 52 k on lead vehicles).

**Metrics:**
- **P**: of the flagged points, the fraction that are moving.
- **R**: of the moving points, the fraction flagged.
- **F1** = 2PR/(P+R) at the chosen threshold.
- **AP**: area under the precision-recall curve over all τ (over the classifier score for learned
  models). Threshold-free.
- **Mism.**: fraction of labelled mismatches flagged (lower is better).
- **Static**: fraction of static points flagged (false-alarm rate).
- **Lead**: point recall, and the fraction of lead object-frames with at least 25% of points
  flagged.

**Reproducibility:** everything was rerun on a second machine (Windows) and every number was
identical (`results/win_rerun`). `scripts/check_results.py` checks 44 report numbers.

---

## Part 5. Results and how to explain them

### 5.1 Main table (Table 1)

| | Method | τ / κ | P | R | F1 | AP | Mism. | Static |
|---|---|---|---|---|---|---|---|---|
| a | Epipolar (t,t+1) | 1.26 / – | 0.578 | 0.228 | 0.327 | 0.270 | 0.88 | 0.6% |
| b | Epipolar (t,t+2) | 5.0 / – | 0.610 | 0.222 | 0.326 | 0.305 | 0.84 | 0.5% |
| c | Epipolar (t,t+4) | 25 / – | 0.587 | 0.189 | 0.285 | 0.289 | 0.75 | 0.5% |
| d | Persistence N=5 | 1.0 / – | 0.625 | 0.214 | 0.318 | 0.286 | 0.67 | 0.5% |
| e | Persistence + grouping | 0.32 / – | 0.619 | 0.254 | 0.360 | 0.287 | 0.48 | 0.7% |
| f | Depth only + grouping (mid-term noise) | – / 6 | 0.534 | 0.482 | 0.507 | – | 0.11 | 2.4% |
| g | (e) + depth (mid-term noise) | 1.26 / 8 | 0.601 | 0.551 | 0.575 | 0.411 | 0.51 | 2.0% |
| h | (e) + robust depth | 1.26 / 8 | 0.632 | 0.534 | 0.579 | 0.424 | 0.50 | 1.6% |
| i | (e) + robust persistent depth | 1.26 / 6 | 0.614 | 0.595 | 0.604 | 0.441 | 0.52 | 2.1% |
| j | **Full pipeline** (i + object vote) | 1.26 / 8 | 0.643 | 0.571 | 0.605 | 0.455 | 0.52 | 1.7% |
| k | Full pipeline, essential matrix | 1.26 / 6 | 0.642 | 0.628 | **0.635** | 0.460 | 0.54 | 1.9% |
| l | Learned, no geometry | – | 0.714 | 0.495 | 0.585 | 0.663 | 0.09 | 0.9% |
| m | Learned + geometry | – | 0.850 | 0.727 | **0.784** | **0.869** | 0.25 | 0.7% |
| n | Learned, no geometry, no position | – | 0.753 | 0.323 | 0.452 | 0.504 | 0.10 | 0.5% |
| o | Learned + geometry, no position | – | 0.734 | 0.721 | 0.728 | 0.786 | 0.44 | 1.4% |
| p | Full pipeline, CoTracker3 | 0.63 / 16 | 0.540 | 0.510 | 0.525 | 0.363 | 0.71 | 2.2% |
| q | Learned + geometry, CoTracker3 | – | 0.826 | 0.675 | 0.743 | 0.831 | 0.37 | 0.7% |

How to talk through it:
- **(a) The test works and its threshold matches theory** (1.26 vs 0.96 px²). It is fairly
  precise (0.58) but finds under a quarter of the movers, because of the blind set.
- **(a-c) Larger gaps raise AP a little but not F1.**
- **(d-e) The mover/mismatch split does its job:**
  - mismatches flagged fall from 88% to 67% (persistence) to 48% (grouping);
  - F1 rises to 0.36.
  - It doesn't address recall, which was never the mismatches' fault.
- **(f-g) The depth test is the single biggest gain:** F1 0.360 to 0.575.
- **(h) The robust noise model** mostly lowers static false alarms (2.0% to 1.6%).
- **(i) Depth persistence** raises recall (0.534 to 0.595).
- **(j) The object vote** trades a little recall for precision at the same F1.
- **(k) The essential matrix** lowers the median static Sampson distance from 0.0050 to
  0.0033 px² (fewer unknowns, uses the known K) and raises every geometric row:
  - two-frame test 0.327 to 0.367;
  - full pipeline 0.605 to 0.635.
- **(l-o) Learned** results are in 5.4.
- **(p-q) CoTracker3** results are in 5.5.

### 5.2 The car in front (Table 2: point recall / object-frames detected)

| Method | $v_o/v_c$ < 0.5 | 0.5-0.9 | 0.9-1.1 | > 1.1 |
|---|---|---|---|---|
| Epipolar (t,t+1) | 0.00 / 0.00 | 0.00 / 0.00 | 0.10 / 0.19 | 0.06 / 0.07 |
| Persistence + grouping | 0.00 / 0.00 | 0.01 / 0.01 | 0.19 / 0.30 | 0.13 / 0.17 |
| Kundu FVB, pers. + grouping | 0.00 / 0.00 | 0.00 / 0.00 | 0.13 / 0.23 | 0.19 / 0.20 |
| Trifocal + grouping | 0.00 / 0.00 | 0.00 / 0.01 | 0.14 / 0.26 | 0.10 / 0.10 |
| Robust persistent depth + grouping + vote | 0.40 / 0.30 | 0.36 / 0.43 | 0.71 / 0.90 | 0.64 / 0.82 |
| Full pipeline (F) | 0.11 / 0.11 | 0.24 / 0.23 | 0.68 / 0.82 | 0.54 / 0.64 |
| Full pipeline (E) | 0.42 / 0.33 | 0.36 / 0.44 | 0.72 / 0.90 | 0.68 / 0.84 |
| Learned + geometry, no position | 0.61 / 0.75 | 0.88 / 0.90 | 0.89 / 1.00 | 0.92 / 1.00 |

Points (object-frames) per bin: 1.6 k (122), 18.6 k (605), 10.9 k (450), 19.9 k (352).

- **Epipolar-type tests are blind below 0.9, exactly as Eq. 2 predicts.** That holds whatever the
  gap, the window, or the grouping, and also for Kundu and trifocal.
- **Depth test: best near matched speed, worst for slow lead cars.** The signal is $(v_o/v_c)/Z$,
  which goes to 0 as the car slows. At 0 the car really is static, which is correct.
- **Why is the full pipeline (F) worse on the lead car than depth alone?** Its κ = 8 was chosen for
  overall F1 and is more conservative than the depth test's own κ = 6. With E, the tuning set
  chose κ = 6, and lead recall matches depth alone.
- **The learned model finds 61-92%.** The ablation shows it relies on the depth inputs (5.4).
- **Ego speed** (Appendix Table A2), recall at 5-10 m/s: epipolar 0.04, full pipeline 0.46,
  with E 0.54.

### 5.3 The OXTS-based F is not an upper bound

- We expected F from GPS/IMU poses to beat the visual F. It is worse: median static residual
  0.0066 vs 0.0050 px², two-frame F1 0.279 vs 0.327.
- Sub-pixel accuracy needs very precise poses and camera-IMU synchronisation and calibration,
  while the visual F is fitted to exactly the pixels we test.
- So we use it only for mismatch labels, and only in frames where it fits. **Never call it an
  upper bound.**

### 5.4 Learned classifier and its ablation

**Geometry is what makes it work:**
- Without geometric inputs, F1 is 0.585, *below* the geometric pipeline (0.605).
- With them, F1 is 0.784.

**Position prior:**
- The no-geometry model leans on image position (cars are in the middle of the road): removing
  $m_x, m_y$ costs it 0.13 F1 (0.585 to 0.452).
- The geometric model loses only 0.06 (0.784 to 0.728).
- So the **no-position model (0.728) is our main learned result**: it can't cheat with a KITTI
  layout prior.

**Ablation of the no-position model (Table 3):**

| Inputs | # | P | R | F1 | AP | Lead R 0.5-0.9 |
|---|---|---|---|---|---|---|
| All | 54 | 0.734 | 0.721 | **0.728** | **0.786** | **0.88** |
| – epipolar scores | 37 | 0.728 | 0.648 | 0.686 | 0.718 | 0.87 |
| – depth (scores + stereo) | 41 | 0.626 | 0.357 | **0.455** | 0.521 | **0.56** |
| – flow | 32 | 0.744 | 0.631 | 0.683 | 0.753 | 0.79 |
| – neighbourhood context | 38 | 0.806 | 0.507 | 0.623 | 0.727 | 0.83 |
| 2 training sequences | 54 | | | 0.50 ± 0.19 | 0.64 ± 0.02 | |
| 5 training sequences | 54 | | | 0.685 ± 0.007 | 0.751 ± 0.012 | |

- **Depth is the one group it can't do without.** Without it, F1 drops to 0.455 and lead recall
  to 0.56. So the learned model finds the lead car **for the same reason the geometric pipeline
  does**.
- Each other group still adds something. Without context the model gets more precise (0.81) but
  finds only half the movers.
- **Data:** going from 5 to 10 sequences still gains 0.04. With 2 sequences, AP stays near 0.64,
  but the out-of-fold threshold is unreliable: for sequences 2 and 3 it is near zero, flagging 96%
  of movers at precision 0.17. That is why the std is ±0.19.

**Stopped car ahead (the position-prior check):**
- Pattern: a model that learned "things in the middle of the road move" would flag a parked car
  ahead.
- We found 22 stopped vehicles ahead in the 21 sequences, 18 of them with the ego car moving.
- On those in the test sequences (4.7 k points), the fraction of points flagged was:

  | Model | Points flagged |
  |---|---|
  | No geometry, with position | 7.9% |
  | No geometry, no position | 0.2% |
  | Learned + geometry, no position | 3.6% |

- The first two rows confirm the prior.
- For the last row, overall static rate is 1.4%, and most of its flags are on one car (seq 20,
  frames 766-836). That is the same frames as the worst false alarms in 5.7. On the other cases it
  flags 0-3%.

### 5.5 CoTracker3 vs KLT

**Tracks:**
- CoTracker3 tracks are longer: median 35 vs 14 frames.
- It keeps fewer points per frame: 1044 vs 1457.
- Its points are **less precise**: the median static Sampson distance is 2.4 times KLT's (0.0120 vs
  0.0050 px²).

**Results:**
- Every threshold on $d_S$ or ρ suffers. The full pipeline drops from 0.605 to 0.525 and needs
  κ = 16.
- Learned + geometry drops from 0.784 to 0.743.

**Why the long tracks don't help:**
- Every test, and the classifier, only looks at frames t-4..t+4, so the extra length is never used.
- CoTracker runs at reduced resolution (384x512), which explains the sub-pixel error.
- KLT refinement of CoTracker tracks lowered the static error from 0.043 to 0.018 px² on 60 frames
  of seq 5, but kept 37% fewer points. It was not evaluated end to end, so it is future work.

### 5.6 Alternatives that did not help (and the reason for each)

**Flow-vector bound (Kundu et al. 2009):**
- Method: with odometry (OXTS here) and $Z \in [Z_{min}=2\text{ m}, \infty)$, a static point can
  only move along its epipolar line between the projections at Z = ∞ and Z = $Z_{min}$.
- Score: max(Sampson, squared distance outside that segment).
- Results with our persistence and grouping (no Bayesian filter): F1 0.354; two frames 0.324;
  gap 4 0.340. That is no better than our 0.360.
- **Why:** a lead car slower than us looks like a static point *farther away*, which is inside the
  allowed segment. The bound only catches a receding car ($v_o > v_c$). That is where its small
  gain is: 0.19 vs 0.13 lead recall above 1.1. It also inherits the OXTS pose errors.

**Three-view transfer:**
- Method:
  - For frames (t, t+2, t+4), get cameras from E between views 1-2, triangulate, then PnP (RANSAC
    plus refinement) for view 3.
  - Triangulate each point as if static and measure its transfer error into view 3.
- Results:
  - F1 0.155; 0.183 with grouping.
  - Replacing the two-view test with it in the full pipeline lowers F1 to 0.538.
- **Why (phantom argument, 2.9):**
  - In steady driving, slow lead cars have transfer error at static level: median 0.64 px, 0.8%
    above the static 95% quantile.
  - Braking segments ($|a| > 1$ m/s²) barely change it: 0.71 px, 1.3%.
  - Low-parallax points make the static error heavy-tailed: 95% quantile 3.4 px vs median
    0.54 px. So the few lead cars that do stand out can't be separated by a threshold.

**LiDAR depth instead of SGBM in the depth test:**
- Lead recall near matched speed rises (0.68 to 0.77).
- But static false alarms rise too (1.7% to 2.6%), and F1 falls to 0.571.
- **Conclusion:** stereo is not the bottleneck. The motion side (ρ from tracks over 4 frames, and
  its noise model) is.

**CoTracker3:** see 5.5.

### 5.7 Failure cases (Fig. 2)

**False alarms.** 2.0% of 3.12 M static test points (61.9 k) are flagged.

- **Source:**

  | Flagged by | Share |
  |---|---|
  | depth score alone | 70% |
  | persistent epipolar alone | 19% |
  | both | 3% |
  | only through the object vote | 7% |

- **Stereo is *not* the main cause.** For depth false alarms with LiDAR support, the SGBM
  disparity error is similar to correct static points:

  | Disparity error | Depth false alarms | Correct static points |
  |---|---|---|
  | median | 0.56 px | 0.51 px |
  | share above 1 px | 31% | 23% |

- **The rate grows with ego speed:** 1.4%, 2.0%, 2.6% and 3.4% (below 1, 1-5, 5-10, above
  10 m/s). Above 1 m/s, 80-85% of false alarms come from the depth score, which points to ρ from
  motion and its noise model.
- **Worst frame (seq 20, frame 803):**
  - The ego car creeps at 0.15 m/s in a queue.
  - The (t, t+4) pair still gets an F instead of a homography.
  - The metric baseline estimated from it is **1.68 m vs OXTS 0.06 m**, so the depth test flags
    almost everything: 1005 false alarms, 917 from depth, although the stereo is ordinary.
  - Frames below 1 m/s hold 30% of all false alarms.
- A smaller group of false alarms sits on dark vegetation and thin structures.

**Misses:**
- **Recall falls with distance:** 0.78 within 10 m, 0.69 at 10-20 m, 0.33 at 20-40 m, 0.25 beyond.
  Both parallax and stereo precision shrink with Z.
- **No stereo:** 17% of misses have no valid stereo. Recall on such points is 0.26, vs 0.60 with
  stereo.
- **Lead vehicles:** 34% of misses, mostly slow ones. Example: seq 20, frame 288, $v_o/v_c = 0.60$
  at 8 m/s, a signal of only 0.6/Z.
- **F/H switch (seq 18, frame 334):** the ego car comes to a stop.
  - Frames 333-335 use the homography and flag two thirds of the cars' points.
  - At 0.02-0.04 m/s the median flow goes back above 0.5 px, so an F is fitted to an essentially
    stationary camera.
  - The movers fit it (median 0.01 px²), and persistence needs 3 of 4 pairs, so all 133 points
    are missed.

### 5.8 Mid-term vs final numbers (they may ask why the numbers changed)

- **Mid-term (stereo labels):**
  - baseline F1 0.36, depth-combined 0.63;
  - τ = 1.0, κ = 8;
  - 3.34 M test points, 6.8% moving.
- **Post-mid fixes, still on stereo labels:** robust noise, depth persistence and the object vote
  took F1 from 0.633 to 0.661.
- **Final (LiDAR labels):** baseline 0.327, full pipeline 0.605.
- The drop is the **label change**, not a regression: on the same LiDAR labels, every component
  still adds.
- The point set changed slightly too: 3.31 M points, 5.9% moving.

---

## Part 6. What is new here

- A measurement of lead-vehicle detection **as a function of the speed ratio $v_o/v_c$**, matched
  to the theory (Eq. 2, the phantom argument), simulation and KITTI. We did not find a study that
  reports this.
- The depth test in **inverse depth**: matched speed (ρ = 0) and a car pulling away (ρ < 0) need no
  special case. It uses a robust per-point noise model, depth persistence and an object vote.
- Honest negative results with the reason for each: Kundu's FVB, three-view transfer, LiDAR depth
  and CoTracker3. In each case we measured *why*, not just that it failed.
- The learned model is analysed rather than just reported:
  - geometry vs no geometry;
  - the position prior (stopped-car test);
  - input-group ablation, which shows it depends on depth.

Closest prior work:
- **Kundu et al. 2009**: epipolar test plus FVB on a robot.
- **Dey et al. 2012**: multi-frame epipolar test.
- **Argyros et al. 1998**: motion vs stereo depth consistency.
- **Lenz et al. 2011**: sparse scene flow from a car.
- **Fanani et al. 2018**: parallel-moving objects with CNN depth.
- **RigidMask, DynaSLAM**: learned and dynamic-SLAM systems.

---

## Part 7. Limitations (say them first)

1. **Noise model too optimistic.** The chosen κ = 6-8 is far above the ~3 a correct Gaussian model
   would need. Failure analysis shows the inverse depth from motion is the weaker side, especially
   near standstill.
2. **F/H switch by median flow** is crude. It caused both the worst false alarms (seq 20 frame 803)
   and whole missed objects (seq 18 frame 334). GRIC or odometry would be better, plus no depth
   test below a minimum translation.
3. **Majority assumption.** If a mover fills most of the image, F fits the mover and the
   background gets flagged. We did not measure how often this happens on KITTI.
4. **Ground truth.**
   - The LiDAR doesn't cover the top third of the image or object borders.
   - Mismatch labels rely on OXTS poses that are good in only 75% of frames.
   - The learned model is trained and tested on one dataset and one camera.
5. **Baseline fidelity.** Our FVB leaves out Kundu's Bayesian filter, uses OXTS as odometry, and
   was not checked line by line against the paper.
6. **Essential matrix** uses RANSAC plus LMedS, not MAGSAC++ (USAC failed). The learned model was
   not retrained on E-based scores.
7. **Short window.** Everything sees only t-4..t+4, so long tracks (CoTracker) are unused.
8. **Uses stereo.** Monocular-only cannot solve the lead car at constant speed (2.9). That is a
   property of the problem, not a flaw of the method, but say it clearly.

Future work (from the report):
- A noise model for ρ from motion, and GRIC/odometry model switching.
- Use long CoTracker3 tracks (summaries over 8-32 frames), and KLT-refined CoTracker tracks.
- Retrain the learned model on E-based scores and on more sequences.

---

## Part 8. Likely questions

**Basics**
- *Epipolar constraint in one line?* A static point's match lies on one line; depth chooses where
  on the line.
- *E vs F?*
  - E is on rays, needs K, has 5 DoF, $E = [t]_\times R$.
  - F is on pixels, has 7 DoF, $F = K^{-\top}EK^{-1}$.
- *Why is F rank 2?* $[t]_\times$ is rank 2. All epipolar lines meet at the epipole, with
  $F e_1 = 0$.
- *Why 7/8/5 points?*
  - F has 8 unknowns up to scale, so 8 linear equations, or 7 with det = 0.
  - E has 5 DoF, so 5 points (Nistér).
- *Why normalise in the 8-point algorithm?* Conditioning. Pixel values near 1000 make the monomials
  span orders of magnitude.
- *Epipole when driving forward?* The focus of expansion.

**Robust estimation**
- *Why not least squares?* Movers and mismatches are outliers.
- *RANSAC vs MAGSAC++?* MAGSAC++ marginalises over noise scale, so it is less threshold-sensitive
  and more accurate.
- *What if movers are the majority?* F locks onto them; this is a known limitation. Fixes: IMU
  rotation prior, temporal smoothing of motion, odometry.
- *Why did E help if K is known anyway?*
  - E has 5 DoF vs 7, so it is fitted with fewer free parameters.
  - Median static Sampson 0.0050 to 0.0033 px².
  - F1 0.605 to 0.635, and recall rises at every ego speed.
- *Why not MAGSAC++ for E?* OpenCV 5.1's USAC returned no E on our data, so we used RANSAC plus an
  LMedS refit.

**Thresholds and evaluation**
- *Where does 3.84σ² come from?* $d_S/\sigma^2 \sim \chi^2_1$, whose 95% point is 3.84; σ = 0.5 gives
  0.96 px². We chose 1.26.
- *Why is κ = 6-8 when theory says ~3?* The noise model is too optimistic. The failure analysis
  points at ρ from motion, not stereo.
- *Nothing is trained in the geometric pipeline, so what is F1 for?* The rule is deterministic,
  but its inputs are noisy; agreement with reality is empirical. τ and κ are the only chosen
  numbers, picked on 0-9 and reported on 10-20. AP shows the whole curve.
- *Why split 0-9 / 10-20?* Different scenes for choosing and reporting: no peeking at test data.
- *How is the learned threshold chosen?* F1-optimal on 5-fold out-of-fold predictions on 0-9,
  split by sequence.
- *Why does τ grow with the gap?* Tracking error accumulates and movers move further, so both
  residual distributions shift up.
- *What is AP?* The area under the PR curve over all thresholds.

**The car in front (the core)**
- *Why can't the epipolar test see it?* It moves radially from the FOE, along its epipolar line,
  so it looks like a static point at depth $\hat Z$.
- *Derive Eq. 2.* See 2.8: equate the image motion closing at $v_c - v_o$ with a static point
  closing at $v_c$.
- *Same speed?* It looks like a point at infinity. *Faster?* Behind the camera.
- *Would more frames or the trifocal tensor help?* No, by the phantom argument (2.9). On KITTI,
  three-view transfer got F1 0.155, and slow lead cars were at static level even when braking.
- *Is it only the lead car?* No: all parallel traffic and pedestrians. That is why epipolar recall
  at 5-10 m/s is 0.04.
- *Isn't stereo cheating?* The problem is provably unobservable from one camera at constant speed,
  so metric information is required.
- *Why inverse depth?* It is finite at infinity, signed, and stereo noise is constant in it.
- *How do you get scale?* $\rho Z = |t|$ for static points, so the median of $\rho_i Z_i$ over
  inliers with Z < 40 m.
- *Why gap 4?* More parallax, which matters near the FOE where the lead car sits.
- *Why are slow lead cars hardest?* The signal $(v_o/v_c)/Z$ goes to 0.
- *Why didn't Kundu's bound catch it?* A slower lead car looks *farther*, which is inside the
  allowed segment. It only catches receding cars.
- *Other ways to break the ambiguity?* Ground plane, object size, CNN depth (Fanani), learned
  segmentation (RigidMask).

**Depth test details**
- *What is the robust noise model?*
  - $\sigma_d = \sqrt{0.5^2+\delta^2}/(fb)$, where δ is the 5x5 disparity spread, so depth edges
    get larger uncertainty.
  - Points with fewer than 20 of 25 valid disparities get no depth.
- *Depth persistence?* The 40% quantile of |z| over t-3..t. It is causal and needs a consistent
  violation.
- *Object vote?*
  - Segments link points by 30 px distance, 2 px flow and stereo inverse depth within 3σ.
  - A segment with at least 50% flagged points is flagged whole.
  - "Majority" mode (also clearing flags) was worse on 0-9.
- *Did LiDAR depth fix it?* No: F1 0.571, and static false alarms rose to 2.6%. The motion side
  limits it.
- *Then what causes the false alarms?*
  - 70% are depth-only, and they grow with ego speed.
  - Near standstill, a wrongly fitted F gives a wrong metric baseline (1.68 m vs 0.06 m).

**Movers vs mismatches**
- *How do you separate them?*
  - Persistence: 3 of 4 pairs must exceed τ.
  - Grouping: 30 px, 2 px flow, at least 3 points.
- *It barely improved F1, so why keep it?* It does its job (88% to 48% of mismatches flagged) and
  raises F1 0.327 to 0.360. Recall was the real problem, and the depth test addresses it.

**Ground truth**
- *How do you know if an object moves?* OXTS world-frame boxes, a ±3 frame line fit, thresholds
  0.5 / 0.75 m/s from the speed histogram, and the band in between ignored.
- *Why ignore 0.5-0.75 m/s?* Box noise makes parked cars look like they move up to about 0.8 m/s.
- *Why LiDAR labels?* Stereo labels shared SGBM errors with the depth test and flattered it
  (0.661 vs 0.605).
- *LiDAR label weaknesses?* No coverage in the top third of the image or at borders, and seq 1
  frames 177-180 have no scan.
- *Is the OXTS F an upper bound?* No. It is worse than the visual F (0.0066 vs 0.0050 px²).

**Learned classifier**
- *Isn't learning against the point of a geometric project?* We use it to measure how much the
  geometry is worth: without geometric inputs it is worse than geometry alone (0.585 vs 0.605),
  and with them it is the best method.
- *How do you know it isn't just learning "middle of the road"?*
  - The no-position model still gets 0.728.
  - On the stopped-car check, the no-geometry model with position flags 7.9% and drops to 0.2%
    without position.
  - Learned + geometry without position flags 3.6%, mostly on one car.
- *What does it rely on?* Depth: dropping it costs 0.27 F1 and halves slow-lead recall.
- *Why gradient-boosted trees and not a neural net?* Tabular per-point inputs of mixed units with
  NaNs, millions of rows, no GPU needed, and they are strong on tabular data. A sequence model
  (GRU/1D CNN) was only worth trying if longer history helped.
- *Overfitting?* It is trained on 0-9 and tested on 10-20 (different scenes), the threshold comes
  from out-of-fold predictions split by sequence, and leaves have at least 200 samples.
- *How much data does it need?* 5 sequences give 0.685; 10 give 0.728. It is still improving.

**Trackers**
- *Why KLT?* Sparse, fast on CPU, sub-pixel accurate, with a per-track forward-backward check.
- *Why is CoTracker3 worse?*
  - It runs at reduced resolution, so it is less precise (2.4x static Sampson). Every threshold
    on $d_S$ or ρ suffers.
  - Its long tracks aren't used by our ±4 frame window.
- *Did you tune CoTracker?* The same detector and budget as KLT and the official checkpoint. KLT
  refinement helped precision but lost 37% of points and was not evaluated end to end.

**Practical**
- *Runtime?* Tracking plus F plus stereo for all 8008 frames takes a few minutes on 10 cores. A full
  evaluation takes about 25 minutes, the learned classifier about 50 minutes (about 10 GB RAM).
  CoTracker needs a GPU.
- *Reproducible?* Yes. A rerun on a second machine gave identical numbers, and
  `scripts/check_results.py` checks 44 report values.
- *What does the stationary case look like?* The homography test; recall 0.73 below 1 m/s.

---

## Part 9. Code map (if they ask you to show something)

| File | What to point at |
|---|---|
| `src/tracking.py` | `Tracker.step`: Shi-Tomasi on a grid, LK 21x21/3 levels, FB check 1 px |
| `src/geometry.py` | `sampson`, `estimate_motion` (MAGSAC++ F + 8-point refit / homography; RANSAC fallback on `cv2.error`), `inverse_depth_from_motion`, `oracle_F` |
| `src/labels.py` | SGBM, object speeds (±3 frame line fit), stereo labels, lead flag and ratio |
| `src/lidar_labels.py` | Velodyne projection, 3D-box containment, 5 px majority |
| `src/cotracker_tracks.py` | CoTracker3 clips (24 frames every 8), tracks carried across clips |
| `scripts/process_sequence.py` | builds `seqXXXX.npz` per sequence (one row per frame and track) |
| `scripts/evaluate.py` | `features()`, `METHODS`, `predict()`, `group_filter`, `segments`, `object_vote`; τ/κ choice on 0-9 |
| `scripts/learned.py` | inputs over t-4..t+4, neighbour context, HGB, out-of-fold threshold |
| `scripts/essential.py`, `kundu.py`, `trifocal.py` | the alternatives |
| `scripts/failure_cases.py`, `stopped_lead.py`, `learned_study.py` | analyses |
| `scripts/demo.py --seq 20 --frame 288` | every model side by side on one frame (green found, red false alarm, blue missed) |
| `scripts/show_results.py` | one HTML page with every table, figure and the reproduction check |

Good demo frames:
- seq 20 frame 288: slow lead car, missed by geometry.
- seq 20 frame 803: creeping in a queue, the worst depth false alarms.
- seq 18 frame 334: the F/H switch miss.
- seq 16: a stopped car ahead.

---

## Part 10. Cheat sheet

**Formulas:**
- Projection: $u = fX/Z + c_x$, $\mathbf x \simeq K\mathbf X$.
- Epipolar constraint: $\mathbf x_2^\top F\mathbf x_1 = 0$, $F = K^{-\top}[t]_\times RK^{-1}$.
- Sampson distance in px². Threshold 3.84σ² = 0.96 px² (chosen 1.26).
- Lead car: $1/\hat Z = (1/Z)(1 - v_o/v_c)$; signal $(v_o/v_c)/Z$.
- Depth from motion: $\mathbf x_2 \simeq K(RK^{-1}\mathbf x_1 + \rho\,\mathbf t)$, scale
  $s = \mathrm{median}(\rho Z)$.
- z-score: $|\rho/s - 1/Z| / \sqrt{(\sigma_\rho/s)^2 + \sigma_d^2}$,
  $\sigma_d = \sqrt{0.5^2+\delta^2}/(fb)$, with $fb ≈ 721.5 × 0.54$.

**Settings:**
- KLT: 21x21, 3 levels, FB 1 px, at most 1500 corners on 8x4.
- MAGSAC++ 1 px; homography if median flow < 0.5 px.
- Persistence: 5 frames (3 of 4). Grouping: 30 px / 2 px / 3.
- Depth test: gap 4, κ = 8 for (F) and 6 for (E), persistence t-3..t, vote at 50%.
- SGBM: 128 disparities, block 5; at least 20 of 25 valid.
- Labels: static < 0.5, moving > 0.75 m/s; LiDAR 5 px majority.
- Lead: lateral < 2 m, 0-40 m ahead, heading < 20°.
- HGB: 300 iterations, 63 leaves, at least 200 samples per leaf, inputs over t-4..t+4, 8 neighbours.

**Numbers:**
- F1: epipolar 0.327; persistence + grouping 0.360; + depth 0.575; full pipeline 0.605; with E
  0.635; learned + geometry no position 0.728 (0.784 with position); learned without geometry
  0.585; CoTracker full pipeline 0.525.
- Lead: epipolar 0% below 0.9; depth 36-71% of points, 90% of cars near matched speed; learned
  61-92%.
- Recall at 5-10 m/s: 0.04 to 0.46 (0.54 with E). Stopped: 0.73.
- Mismatches flagged: 88% to 48%. Static false alarms: 0.6% to 1.7%.
- Stereo vs LiDAR labels: 0.661 vs 0.605. LiDAR depth in the test: 0.571. Kundu 0.354. Trifocal
  0.155.
- False alarms: 70% depth-only; 30% in frames below 1 m/s; worst frame has a 1.68 m vs 0.06 m
  baseline.
- Data: 21 sequences, 8008 frames; test 3.31 M points, 5.9% moving, 52 k lead.
