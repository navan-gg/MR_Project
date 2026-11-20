# Viva preparation

How to use this file: read Part 1 for the 1-minute pitch, Part 2 for the theory (written from
zero), Parts 3-5 for what we actually built and found, and Part 7 for likely questions. Part 8 is
a one-page cheat sheet to look at just before going in.

All numbers here are from `mid_report.pdf` (test sequences 10-20 unless stated otherwise).

---

## Part 1. The project in one minute

> A camera moves through a scene. Almost everything it sees is static, and static points must
> obey one geometric rule between two frames: the **epipolar constraint**. We estimate that rule
> (the fundamental matrix F) from the majority of points and flag the points that break it as
> moving. Two problems: (1) a wrong track also breaks the rule, so we separate real movers from
> mismatches using persistence over time and spatial grouping; (2) some moving objects do *not*
> break the rule at all, most importantly **the car directly in front**, driving in the same
> direction. We show why (it looks exactly like a static object at a different depth), and we
> catch it by comparing the depth implied by motion with depth measured by stereo. On KITTI the
> plain epipolar test gets F1 0.36 and finds none of the lead car below 0.9 of our speed; adding
> the depth test brings F1 to 0.63 and finds most of the lead car. Next: the same pipeline on a
> handheld Intel RealSense D455 on campus.

Three sentences if they cut you off:
1. Static points obey the epipolar constraint; violators are moving or mismatched.
2. Objects moving parallel to the camera (the car in front) obey it too, so the test is blind to
   them, and no number of frames fixes this while speeds are constant.
3. Measured depth breaks the ambiguity: we compare motion-depth with stereo-depth.

---

## Part 2. The theory, from zero

### 2.1 How a camera forms an image (pinhole model)

Put the camera at the origin looking along the Z axis. A 3D point $(X, Y, Z)$ in front of it lands
on the image at

$$u = f\frac{X}{Z} + c_x, \qquad v = f\frac{Y}{Z} + c_y$$

- $f$ is the focal length in pixels (KITTI: about 721.5 px), $(c_x, c_y)$ is the image centre.
- **Dividing by Z is the key fact.** Far things look small and move little; you lose depth. Any
  point on the same ray from the camera centre lands on the same pixel.

We pack $f, c_x, c_y$ into the **intrinsic matrix**

$$K = \begin{pmatrix} f & 0 & c_x \\ 0 & f & c_y \\ 0 & 0 & 1 \end{pmatrix}.$$

**Homogeneous coordinates.** We write a pixel as $(u, v, 1)$ and agree that $(\lambda u, \lambda v, \lambda)$
means the same pixel. This turns the division by Z into a matrix
multiplication: $\mathbf{x} \simeq K \mathbf{X}$ ("$\simeq$" = equal up to scale). It is just a
bookkeeping trick that makes all the formulas below linear.

$K^{-1}\mathbf{x}$ undoes the intrinsics and gives the **viewing ray** (direction) of a pixel.
These are called *normalised coordinates*.

### 2.2 Two views of the same point: epipolar geometry

Take two frames from a moving camera. Call the camera centres $C_1$ and $C_2$; the line between
them is the **baseline**. A static 3D point $P$ is seen at pixel $\mathbf{x}_1$ in frame 1 and
$\mathbf{x}_2$ in frame 2.

The three points $C_1$, $C_2$, $P$ form a triangle, so they lie in one plane: the
**epipolar plane**.

Now pretend we only know $\mathbf{x}_1$. We know $P$ is somewhere on the ray from $C_1$ through
$\mathbf{x}_1$, but not how far (depth unknown). Every candidate position along that ray lies in
the same epipolar plane, so in frame 2 every candidate projects onto **one line**: where the
epipolar plane cuts image 2. That is the **epipolar line** of $\mathbf{x}_1$.

> **Epipolar constraint:** the match of a static point must lie on its epipolar line. Depth
> decides *where* along the line, but it can never be *off* the line.

- The **epipole** is the image of the other camera's centre. All epipolar lines pass through it.
- **Forward motion (driving or walking):** the epipole is the point the camera is heading
  towards, the **focus of expansion (FOE)**, near the image centre. Static points stream radially
  away from it, and the epipolar lines are the rays out of the FOE. Picture driving at night:
  everything flows outward from the point you are driving towards.

### 2.3 Writing it as an equation: essential and fundamental matrices

Let the camera move by rotation $R$ and translation $\mathbf{t}$, so a point with coordinates
$\mathbf{X}_1$ in camera 1 has coordinates $\mathbf{X}_2 = R\mathbf{X}_1 + \mathbf{t}$ in camera 2.

The vectors $\mathbf{X}_2$, $\mathbf{t}$ and $R\mathbf{X}_1$ all lie in the epipolar plane. Three
vectors in one plane have zero "triple product":
$\mathbf{X}_2 \cdot (\mathbf{t} \times R\mathbf{X}_1) = 0$. Writing the cross product as a matrix
$[\mathbf{t}]_\times$:

$$\mathbf{X}_2^\top \underbrace{[\mathbf{t}]_\times R}_{E}\, \mathbf{X}_1 = 0.$$

- $E$ is the **essential matrix**. It works on viewing rays (normalised coordinates), so it needs
  $K$. It has 5 degrees of freedom (3 rotation + 2 for the direction of $\mathbf{t}$; the length
  of $\mathbf{t}$ is lost, see 2.9).
- Substituting rays $= K^{-1}\mathbf{x}$ gives the same rule in pixels:

$$\boxed{\mathbf{x}_2^\top F\, \mathbf{x}_1 = 0}, \qquad F = K^{-\top} E K^{-1}.$$

- $F$ is the **fundamental matrix**: 3x3, defined only up to scale, rank 2, so 7 degrees of
  freedom. $F\mathbf{x}_1$ is the epipolar line in image 2 (a line $(a,b,c)$ means
  $au + bv + c = 0$).
- One correspondence gives one equation, so 8 correspondences determine F linearly (7 with the
  rank-2 condition).

### 2.4 Estimating F when some points are wrong: RANSAC and MAGSAC++

We do not know F; we estimate it from the tracked points. But some points are on moving objects
and some tracks are wrong, and a plain least-squares fit would be pulled off by them.

**Eight-point algorithm.** Stack the 8+ equations $\mathbf{x}_2^\top F\mathbf{x}_1 = 0$, solve
for the 9 entries of F by SVD, then force rank 2. Hartley's **normalisation** (shift the points
so their centroid is at 0 and scale them to average distance $\sqrt{2}$) is essential: pixel
coordinates around 1000 make the system badly conditioned without it.

**RANSAC** (random sample consensus): repeat many times: pick 7-8 random matches, fit F, count how
many other points agree with it (error below a threshold). Keep the F with the most agreement.
This works as long as the static points are the **majority**: random samples that happen to be
all-static produce the F that most points agree with.

**MAGSAC++** (what we use, `cv2.USAC_MAGSAC`): same idea, but instead of a hard in/out threshold
it averages over a range of possible noise levels and weights each point by how likely it is to
be an inlier. Practical effect: less sensitive to the threshold you pick, more accurate F. We then
refit F on its inliers with the normalised eight-point algorithm.

### 2.5 How badly does a point break the rule? The Sampson distance

For a perfect static match $\mathbf{x}_2^\top F\mathbf{x}_1 = 0$. With noise it is a small
number, but that raw number (the *algebraic error*) has no units and changes with where the point
is in the image. We want an error in **pixels**.

- **Geometric error (ideal):** the smallest total amount, in pixels, by which you would have to
  nudge $\mathbf{x}_1$ and $\mathbf{x}_2$ so they satisfy the constraint exactly. Computing it
  exactly needs an iterative optimisation per point.
- **Sampson distance (what we use):** a first-order (linearised) approximation of the geometric
  error. Divide the algebraic error by how fast it changes when you move the points:

$$d_S = \frac{(\mathbf{x}_2^\top F\mathbf{x}_1)^2}{(F\mathbf{x}_1)_1^2 + (F\mathbf{x}_1)_2^2 + (F^\top\mathbf{x}_2)_1^2 + (F^\top\mathbf{x}_2)_2^2}$$

  Units: **pixels squared**. Intuition: it is roughly the squared distance of the point from its
  epipolar line, shared between the two images. For comparison, the distance of $\mathbf{x}_2$
  from its epipolar line alone is

  $$\frac{|\mathbf{x}_2^\top F\mathbf{x}_1|}{\sqrt{(F\mathbf{x}_1)_1^2 + (F\mathbf{x}_1)_2^2}}$$

  and Sampson adds the other image's term to the denominator.

**Choosing the threshold from theory (χ²).** Suppose each pixel coordinate of a correct track has
Gaussian noise with standard deviation σ. The epipolar constraint is one equation, so for static
points $d_S/\sigma^2$ follows a **chi-square distribution with 1 degree of freedom**. 95% of a
$\chi^2_1$ variable lies below 3.84, so 95% of static points have

$$d_S < 3.84\,\sigma^2 = 0.96\ \text{px}^2 \quad (\sigma = 0.5\ \text{px}).$$

Our threshold search on sequences 0-9 picked **τ = 1.0 px²**, essentially the theoretical value.
This is a good sign that the noise model is right.

### 2.6 When F does not exist: stopped camera, pure rotation, flat scenes

If the camera does not translate ($\mathbf{t} = 0$), $E = [\mathbf{0}]_\times R = 0$: the
constraint says nothing. This happens when the car stops at a light, or (for the handheld D455)
when you just turn the camera.

In that case there is no parallax at all: every static point, at any depth, moves according to
one **homography** $H = KRK^{-1}$ (just $H = I$ if the camera is completely still). So we switch
models: if the median flow is below 0.5 px we fit H with MAGSAC++ and use the transfer error
$\|H\mathbf{x}_1 - \mathbf{x}_2\|^2$ instead of Sampson.

This is actually the **easiest** case: a homography pins each point to one exact position (not a
whole line), so any moving object shows up. That is why the baseline finds 73% of moving points
when the car is stopped but only 5-15% while driving.

(The other degenerate case: if almost all points lie on one plane, e.g. only road visible, F is
not unique. Torr's GRIC criterion is the principled way to pick between F and H; we only use the
flow check.)

### 2.7 The blind spot: motion inside the epipolar plane

The epipolar test only checks that a point stays on its line. **It cannot see motion along the
line.** A point that moves while staying in its epipolar plane just looks like a static point at a
different depth.

For forward motion the epipolar lines are rays out of the FOE. Any object moving **parallel to
the camera's direction of travel** keeps moving radially from the FOE, i.e. along its epipolar
line. That includes:
- the car in front in our lane (the important one: it is what we could crash into),
- cars in neighbouring lanes going our way or the opposite way,
- pedestrians walking along the pavement.

So the blind spot is not a rare corner case: on a road, most traffic moves roughly parallel to
us. That explains the low recall of the baseline while driving.

### 2.8 Why the car in front looks static: Eq. 2

Simple 1D picture. We drive at $v_c$. A car ahead, at depth Z and sideways offset X, drives at
$v_o$ in the same direction. Its image position is $u = fX/Z$.

- The gap closes at rate $v_c - v_o$, so Z shrinks at that rate and the image moves at
  $\dot u = fX(v_c - v_o)/Z^2 = u\,(v_c - v_o)/Z$.
- A truly static point on the same ray ($\hat X/\hat Z = X/Z$, same pixel u) but at depth
  $\hat Z$ would close at $v_c$, so its image would move at $\dot u = u\, v_c/\hat Z$.

The image only shows u and its motion. Equal motion, $v_c/\hat Z = (v_c - v_o)/Z$, means the car
looks exactly like a static point at depth $\hat Z$ with

$$\boxed{\frac{1}{\hat Z} = \frac{1}{Z}\Bigl(1 - \frac{v_o}{v_c}\Bigr)}\qquad\text{(Eq. 2)}$$

Read it case by case (this is the most useful intuition for the viva):

| car ahead | $v_o/v_c$ | looks like a static point... |
|---|---|---|
| parked | 0 | at its true depth (correct: it *is* static) |
| half our speed | 0.5 | **twice as far** away |
| same speed | 1 | **at infinity** (like the moon "following" the car) |
| faster than us | > 1 | **behind the camera** (negative depth) |
| coming towards us | < 0 | **closer** than it really is |

In every case it stays on its epipolar line, so the Sampson distance is at noise level whatever
the speed. Our simulation confirms this: the lead car's Sampson distance stays around 0.12 px²
for every speed ratio, far under the 0.96 px² threshold.

### 2.9 Why more frames (trifocal tensor) do not fix it

Idea: with three frames there are more constraints (the **trifocal tensor** relates three views;
given a point's position in views 1 and 2 and the three cameras, you can *transfer* it, i.e.
predict where a static point must appear in view 3). Does a third frame expose the lead car?

**Not while both speeds are constant.** Take the "phantom" static point with every coordinate
scaled by $k = v_c/(v_c - v_o)$: $\hat X = kX$, $\hat Y = kY$, $\hat Z_0 = kZ_0$. At every time
$t$ its image is

$$\frac{f\hat X}{\hat Z_0 - v_c t} = \frac{fkX}{k\,(Z_0 - (v_c - v_o)t)} = \frac{fX}{Z_0 - (v_c - v_o)t},$$

exactly the car's image. So the car's whole track is identical to that of a static point, for
any number of frames. No multi-frame or bundle-adjustment method can tell them apart from images
alone. Only a **change** in relative speed (braking, accelerating, turning) breaks the phantom.

Our simulation measured how much: the three-view transfer error is lowest (noise level,
1.0-1.2 px) at constant relative velocity and only reaches 1.6 px at 8 m/s² of relative
acceleration (hard braking), with frames 0.2 s apart. That is barely above noise, so we keep the
trifocal test as a secondary cue.

> **Big picture:** with one camera and constant speeds, the car in front is *unobservable*. You
> need extra metric information. That is why we use measured depth (stereo on KITTI, the D455
> depth stream later).

(Bonus: the phantom is scaled by $k$ in height too, so a phantom further away would sit *below
the road*. A ground-plane assumption, or a bound on plausible depths as in Kundu et al.'s
"flow-vector bound", is another way to break the ambiguity.)

### 2.10 Breaking the ambiguity with depth: the depth-consistency test

Plan: for each point compute the depth the motion implies (assuming the point is static) and
compare it with the depth a depth sensor measures. For static points they agree; for the lead car
they differ exactly as Eq. 2 says.

**Step 1: depth from motion.** From F (with K) we get $E = K^\top F K$ and decompose it into $R$
and a translation direction $\hat{\mathbf{t}}$ (unit length; `cv2.recoverPose`). For a static
point, $\mathbf{x}_2 \simeq K(RK^{-1}\mathbf{x}_1 + \rho\,\hat{\mathbf{t}})$ with
$\rho = |\mathbf{t}|/Z$. Each point gives two equations and one unknown, $\rho$, so we solve it by
linear least squares, together with its standard error $\sigma_\rho$ for 0.5 px noise.

Why **inverse depth** $\rho$ and not depth Z:
- Points at infinity (and the matched-speed lead car) have $\rho = 0$, a normal finite number,
  instead of $Z = \infty$.
- A car pulling away gives $\rho < 0$ ("behind the camera") instead of a nonsense depth.
- Stereo error is constant in inverse depth: stereo gives $Z = fb/d$ (b = baseline 0.54 m, d =
  disparity), so $1/Z = d/(fb)$ and a disparity error of $\sigma_d$ px is an inverse-depth error
  of $\sigma_d/(fb)$, the same at every depth. With 0.5 px: 
  $0.5/(721.5 \times 0.54) \approx 0.0013\ \text{m}^{-1}$.

**Step 2: fix the scale.** One camera cannot tell how far it moved (a scene twice as big, filmed
moving twice as far, looks identical), so $\rho$ is only known up to the unknown $|\mathbf{t}|$.
For static points $\rho_i Z_i = |\mathbf{t}|$, so we estimate $s = \text{median}(\rho_i Z_i^{\text{stereo}})$
over the inliers of F with stereo depth under 40 m. The median ignores the movers.

**Step 3: compare.** $\rho_i/s$ is the motion-implied inverse depth; $1/Z_i^{\text{stereo}}$ the
measured one. Divide the difference by its combined standard deviation to get a z-score:

$$|z_i| = \frac{|\rho_i/s - 1/Z^s_i|}{\sqrt{(\sigma_{\rho,i}/s)^2 + (\sigma_d/fb)^2}} > \kappa$$

**What to expect for the lead car.** By Eq. 2 the difference is $(v_o/v_c)/Z$. Example: car at
15 m at half our speed: true inverse depth 0.067, apparent 0.033, a difference of 0.033 m⁻¹,
about 25 times the stereo noise. It gets hard when
- the car is slow relative to us ($v_o/v_c$ small: the difference shrinks to zero, and at 0 the
  car is genuinely static);
- the car is far away (1/Z small);
- the car is near the FOE, where there is little image motion, so $\sigma_\rho$ is large. The lead
  car is always near the FOE, which is why we use frames $(t, t+4)$: a longer baseline gives more
  parallax.

### 2.11 Movers versus mismatches

A violation means "moving **or** wrong track". Two cheap cues tell them apart:

- **Persistence over time.** A bad track usually jumps once (KLT slips onto a neighbouring
  corner) and then follows the wrong but static feature, so it breaks the constraint in one frame
  pair only. A moving object breaks it in every pair. Over 5 frames we have 4 consecutive Sampson
  distances; we take the second smallest (the 40% quantile), so 3 of the 4 pairs must exceed τ.
- **Spatial grouping.** A moving object is a rigid body covered by many points that move
  together; a mismatch is usually alone. We link flagged points within 30 px whose flow vectors
  differ by less than 2 px and drop groups of fewer than 3 points.

### 2.12 Tracking: where the points come from

- **Shi-Tomasi corners:** points where the image changes strongly in two directions (a corner),
  measured by the smaller eigenvalue of the local gradient matrix. On an edge you can only track
  across it, not along it (the **aperture problem**); corners can be tracked in both directions.
  We spread them on an 8x4 grid, up to 1500 points.
- **Pyramidal Lucas-Kanade (KLT):** assume a small window (21x21 px) keeps its brightness and
  solve for its shift by least squares; a 3-level image pyramid handles large motions (coarse to
  fine).
- **Forward-backward check:** track forward, then track the result backward; if it does not return
  within 1 px of where it started, drop the track. New corners are added each frame.

---

## Part 3. Our pipeline, step by step

Per frame t (`scripts/process_sequence.py`):
1. Track points with KLT (2.12).
2. For frame gaps 1, 2 and 4: estimate F with MAGSAC++ (1 px) and refine with 8-point, or H if
   the median flow is below 0.5 px (2.4, 2.6). Store each point's Sampson distance.
3. Recover R, t; compute inverse depth from motion ρ and its error (2.10).
4. Stereo depth from the right camera with OpenCV SGBM (semi-global matching).
5. Ground-truth labels for every point (Part 4).

Then (`scripts/evaluate.py`):
6. Baseline: moving if $d_S > \tau$.
7. Persistence over 5 frames, then spatial grouping (2.11).
8. Depth test: flag if $|z| > \kappa$ for gap 4, OR-ed with the epipolar flags, then grouping.
9. Pick τ and κ on sequences 0-9, report on 10-20.

Speed: about 8 frames/s per CPU core; all 8008 frames in a few minutes on 10 cores.

---

## Part 4. Ground truth and evaluation

**Dataset.** KITTI tracking: 21 training sequences (8008 frames) from a car in Karlsruhe, with a
stereo camera pair (0.54 m baseline), a GPS/IMU unit (OXTS) and hand-labelled 3D boxes with track
IDs for cars, vans, trucks, pedestrians and cyclists.

**Is each object moving?** The 3D boxes are given relative to the camera, which itself moves. We
use the OXTS poses to put every box in a fixed world frame, then fit a line to its position over
±3 frames to get its speed. From the speed histogram (report Table A1): parked cars sit below
0.5 m/s (label noise), moving cars above 1 m/s, pedestrians at 1-2 m/s. So:
static < 0.5 m/s, moving > 0.75 m/s, and the band in between is ignored rather than guessed.

**Is each point moving?** A point is *moving* if it lies in the 2D box of a moving object **and**
its stereo depth places it inside the 3D box (2D boxes contain background pixels too). Points in
moving boxes without valid depth, in `DontCare` regions or on ambiguous-speed objects are ignored.
Everything else is static.

**Mismatch labels.** A static point is a mismatch if it breaks the epipolar constraint under an F
built from the OXTS poses (Sampson > 4 px², i.e. 2 px). We only trust this in frames where that F
fits the static points well (median < 0.05 px²).

**Lead vehicle.** A moving car/van/truck less than 2 m to the side, 0-40 m ahead, heading within
20° of our direction. Its speed ratio $v_o/v_c$ uses the part of its world velocity along our
direction of travel.

**Metrics** (point level):
- **Precision:** of the points we flagged as moving, the fraction that really are moving.
- **Recall:** of the truly moving points, the fraction we flagged.
- **F1:** $2PR/(P+R)$, one number for one threshold that is only high if both are.
- **AP (average precision):** area under the precision-recall curve as τ sweeps over all values.
  Threshold-independent, so it compares methods fairly.
- Lead vehicle: point recall, and the fraction of lead object-frames with at least 25% of their
  points flagged.

**"Tuning" means picking two numbers, not training.** Nothing is learned. The only free choices
are τ (Sampson threshold) and κ (z-score threshold). We pick them for the best F1 on sequences
0-9 and report on the unseen sequences 10-20, so the numbers are not flattered by choosing
thresholds on the test data.

---

## Part 5. Results and how to explain them

### Main table (test sequences 10-20, 3.34 M points, 6.8% moving)

| Method | τ (px²) | P | R | F1 | AP | mismatches flagged |
|---|---|---|---|---|---|---|
| Epipolar baseline (t, t+1) | 1.0 | 0.61 | 0.25 | 0.36 | 0.31 | 88% |
| Epipolar baseline (t, t+2) | 4.0 | 0.65 | 0.25 | 0.36 | 0.35 | 86% |
| Epipolar baseline (t, t+4) | 20.0 | 0.64 | 0.21 | 0.32 | 0.34 | 76% |
| Persistence N=5 | 0.8 | 0.67 | 0.24 | 0.35 | 0.33 | 66% |
| Persistence N=5 + grouping | 0.3 | 0.66 | 0.26 | 0.37 | 0.32 | 47% |
| Depth test only (κ=6) + grouping | - | 0.60 | 0.53 | 0.56 | - | 13% |
| Persistence + grouping + depth (κ=8) | 1.0 | 0.66 | **0.61** | **0.63** | **0.48** | 51% |
| Epipolar with F from OXTS poses | 2.5 | 0.51 | 0.21 | 0.30 | 0.25 | - |

How to talk about it:
- **Baseline works and its threshold matches theory** (1.0 vs 0.96 px²). Precise but low recall,
  because of the blind spot (2.7).
- **Recall depends hugely on ego speed** (report Table A2): stopped 0.73 (homography case), driving
  0.05-0.15. Same reason.
- **Mover/mismatch split does its job** (88% → 47% of mismatches flagged, mismatches go from 35%
  to 23% of the false positives) but barely moves F1 (0.36 → 0.37), because mismatches were never
  the main problem; recall was.
- **The depth test is what moves recall** (0.25 → 0.61; at 5-10 m/s from 0.05 to 0.48).
- **Cost:** false alarms on static points rise from 0.7% to 1.9%, mostly on low-texture road and
  thin structures where SGBM stereo fails.

### Lead vehicle (point recall / object-frames detected)

| Method | $v_o/v_c$ < 0.5 | 0.5-0.9 | 0.9-1.1 | > 1.1 |
|---|---|---|---|---|
| Epipolar baseline | 0.00 / 0.00 | 0.00 / 0.00 | 0.14 / 0.21 | 0.08 / 0.09 |
| Persistence + grouping | 0.00 / 0.00 | 0.01 / 0.01 | 0.21 / 0.33 | 0.13 / 0.18 |
| Depth test only + grouping | **0.37 / 0.33** | **0.37 / 0.45** | **0.75 / 0.91** | **0.67 / 0.86** |
| Combined | 0.15 / 0.18 | 0.24 / 0.29 | 0.66 / 0.85 | 0.51 / 0.70 |

- Epipolar test: essentially blind, exactly as Section 2.8 predicts.
- Depth test: best near matched speed (91% of lead cars detected), worst for slow cars, exactly as
  Eq. 2 predicts (difference $(v_o/v_c)/Z$ shrinks).
- The combined method is *worse* on the lead car than depth-only because its κ = 8 was chosen
  for overall F1, which makes it more conservative.

### Simulation
- Eq. 2 holds to within 0.01 for all speed ratios (including 1 → zero and > 1 → negative).
- Lead car's Sampson distance ≈ 0.12 px² at every speed ratio.
- Trifocal transfer error: noise level at constant relative velocity, at most 1.6 px at 8 m/s².

### Negative result: GPS/IMU poses are not an "upper bound"
We expected F from the OXTS poses to beat the estimated F. It does not: static residual median
0.0066 vs 0.0050 px², clearly off in frames holding 25% of the test points, AP 0.25 vs 0.31.
Likely reasons: small pose errors and camera-OXTS timing/calibration offsets matter at sub-pixel
level, while the visual F is fitted directly to the pixels we test. We use it only for mismatch
labels in frames where it fits.

---

## Part 6. Limitations (say these before they do)

1. **κ = 8 vs theoretical ~3.** The z-score threshold that worked best is far above what a correct
   noise model would need. Our uncertainty estimate is too optimistic, probably on the stereo
   side (SGBM errors are not 0.5 px Gaussian; they are occasional gross failures). Next step.
2. **Static false alarms 0.7% → 1.9%** from stereo failures on texture-less road.
3. **Labels and the depth test both use SGBM stereo.** Stereo errors could bias both the same way.
   LiDAR labels would be cleaner (we skipped the 37 GB download).
4. **Majority assumption.** If a moving object covers most of the image (a truck right in front),
   RANSAC may fit F to the truck and call the background moving.
5. **We estimate F although K is known.** The essential matrix (5-point) has fewer unknowns and is
   likely more stable; worth trying.
6. **Recall is still 0.61** overall: parallel-moving traffic without good stereo stays hidden.
7. **KITTI is a car; our hardware is handheld walking.** Slower, shakier, rotation-heavy motion
   means less parallax and more homography-like frames. The D455 depth is also shorter range.

---

## Part 7. Likely viva questions

**Basics**

- **What is the epipolar constraint, intuitively?** A static point seen in frame 1 can only appear
  on one line in frame 2; depth decides where on the line. Off the line → moving or wrong match.
- **What is the difference between E and F?** E works with viewing rays (needs K), 5 DoF:
  $E = [\mathbf{t}]_\times R$. F works with pixels, 7 DoF: $F = K^{-\top}EK^{-1}$.
- **Why is F rank 2?** $[\mathbf{t}]_\times$ is rank 2 (it maps $\mathbf{t}$ to zero), so F is
  too. Geometrically, all epipolar lines pass through the epipole $\mathbf{e}$, with
  $F\mathbf{e}_1 = 0$.
- **Why 7 or 8 points?** 9 entries minus scale = 8 unknowns, one equation per match; 7 if you
  also use det F = 0.
- **Why normalise in the 8-point algorithm?** Pixel coordinates of ~1000 make the products in the
  linear system span orders of magnitude; normalising conditions it.
- **What is the epipole for a car driving forward?** The focus of expansion, near the image
  centre, where the car is heading.

**Robust estimation**

- **Why RANSAC/MAGSAC++ and not least squares?** Moving points and mismatches are outliers that
  would drag a least-squares F. RANSAC fits to random minimal samples and keeps the model most
  points agree with.
- **Why MAGSAC++ over RANSAC?** It marginalises over the noise scale instead of using one hard
  threshold, so it is less threshold-sensitive and more accurate. Available in OpenCV as
  `USAC_MAGSAC`.
- **What if the moving object is the majority?** Then RANSAC can lock onto it. A known failure
  mode; an IMU rotation prior or temporal smoothing of the motion would help.

**Sampson distance and thresholds**

- **Why Sampson and not the algebraic error?** Algebraic error has no units and depends on point
  position and the scale of F. Sampson is a first-order approximation of the geometric error in
  px², cheap and in closed form.
- **Why is the threshold 3.84σ²?** For correct matches with Gaussian pixel noise, $d_S/\sigma^2$
  is $\chi^2$ with 1 DoF (one constraint); 3.84 is its 95% point. With σ = 0.5 px that is
  0.96 px²; our search picked 1.0.
- **This is deterministic; what are you training? What is the point of F1?** Nothing is trained.
  We only choose τ and κ, on sequences 0-9, and report on 10-20 so we did not choose them on test
  data. The rule is deterministic but its inputs (tracking, stereo, F) are noisy, so whether it
  agrees with reality is an empirical question; precision/recall measure that, and the PR curve
  shows every threshold. F1 just summarises one point on the curve. τ came out at the theoretical
  value anyway.
- **Why does the threshold grow with the frame gap (1 → 4 → 20 px²)?** Over longer gaps tracking
  error accumulates and moving objects move further, so both static residuals and moving
  residuals grow.

**The car in front (core of the project)**

- **Why can't the epipolar test see the car in front?** It moves parallel to us, so it stays in its
  epipolar plane and moves along its epipolar line (radially from the FOE). It looks like a static
  point at a different depth (Eq. 2).
- **Derive Eq. 2.** Section 2.8: equate the image motion of the car, closing at $v_c - v_o$, with
  that of a static point closing at $v_c$.
- **What does a car at the same speed look like?** A static point at infinity, like the moon.
- **And a faster car?** A point behind the camera (negative inverse depth).
- **Wouldn't more frames help? What about the trifocal tensor?** Not at constant speeds: a scaled
  "phantom" static point produces the identical track for all time (Section 2.9). Only relative
  acceleration helps, and in simulation even hard braking only raises the transfer error from
  ~1.1 to 1.6 px.
- **Is it only the car in front?** No, anything moving parallel to the camera: cars in other
  lanes, oncoming cars, pedestrians along the road. That is why baseline recall drops to 5-15%
  while driving.
- **Isn't using stereo cheating for a monocular method?** The geometry proves monocular images
  alone cannot resolve this case at constant speed, so extra metric information is required. The
  topic itself suggests depth consistency, and the D455 provides depth.
- **Why inverse depth?** Finite at infinity, signed for "behind the camera", and stereo error is
  constant in inverse depth (Section 2.10).
- **How do you get the scale?** Monocular translation is known only up to scale. For static
  points $\rho Z = |\mathbf{t}|$, so we take the median of $\rho_i Z_i^{\text{stereo}}$ over F's
  inliers.
- **Why frame gap 4 for the depth test?** More translation → more parallax → smaller error in ρ,
  which matters most near the FOE, exactly where the lead car is.
- **Why is the slow lead car hardest for the depth test?** The difference between apparent and
  true inverse depth is $(v_o/v_c)/Z$, which goes to zero as the car slows (at zero it is truly
  static).
- **Other ways to resolve the ambiguity?** Ground plane (the phantom would be below the road),
  bounds on plausible depth (Kundu et al.'s flow-vector bound), known object size, learned
  monocular depth (Fanani et al.), or a learned motion segmenter (RigidMask).

**Movers vs mismatches**

- **How do you tell a mover from a wrong track?** Persistence (a mismatch jumps once, a mover
  violates every pair; 3 of 4 pairs must exceed τ) and grouping (movers are coherent groups of 3+
  points with similar flow; mismatches are isolated).
- **It barely improved F1. Why keep it?** It does what it was designed for (88% → 47% of
  mismatches flagged), and mismatches will matter more on handheld data with blur. It just does not
  address recall, which the depth test does.

**Data and evaluation**

- **How do you get ground truth for "moving"?** KITTI 3D boxes put into the world frame with the
  OXTS poses, speed from a line fit over ±3 frames, thresholds 0.5/0.75 m/s from the speed
  histogram; points labelled via 2D box + stereo depth inside the 3D box.
- **Why ignore 0.5-0.75 m/s?** Box-position noise makes parked cars appear to move at up to ~0.8
  m/s; a single threshold would mislabel them. Ignoring a small band is safer than guessing.
- **Why no LiDAR?** 37 GB download; we labelled mismatches with the OXTS-based F instead, and only
  in frames where it fits.
- **Why is F from GPS/IMU worse than the estimated one?** Sub-pixel accuracy needs very precise
  poses and camera-IMU synchronisation/calibration; the visual F is fitted to exactly the pixels
  we test. So it is not an upper bound.
- **Why split sequences 0-9 / 10-20?** Different scenes for choosing thresholds and for
  reporting, so the result generalises.
- **What is AP?** Area under the precision-recall curve over all thresholds.

**Tracking and implementation**

- **Why KLT and not deep optical flow?** Sparse, fast on CPU, sub-pixel accurate, and the
  forward-backward check gives a reliability test per track.
- **What is the forward-backward check?** Track forward then back; drop the track if it does not
  return within 1 px.
- **What happens when the car stops?** Median flow < 0.5 px → F undefined → homography; any
  moving object breaks it, so recall is 73% there.
- **How fast is it?** About 8 frames/s per CPU core including stereo; all 8008 frames in a few
  minutes on 10 cores.

**Novelty and next steps**

- **What is new here?** We did not find a study that measures how lead-vehicle detection depends
  on the speed ratio $v_o/v_c$. We give the theory (Eq. 2, the phantom argument), test it in
  simulation and measure it on KITTI. The inverse-depth formulation handles matched-speed and
  pulling-away cars with one threshold.
- **Closest prior work?** Kundu et al. 2009 (epipolar test + flow-vector bound on a robot);
  Fanani et al. 2018 (parallel-moving objects resolved with CNN depth); Argyros et al. 1998
  (motion vs stereo depth consistency).
- **What next?** D455 handheld recordings (a teammate walking ahead = the lead-car analogue),
  fixing the depth-test noise model, the trifocal test on real data, the Kundu baseline.
- **Why the D455?** It gives RGB (global shutter), depth from active IR stereo and an IMU in one
  device, so the same depth test runs unchanged. Its depth error grows quickly with distance, so
  the person walking ahead should stay within a few metres.

---

## Part 8. Cheat sheet

Formulas:
- Projection: $\mathbf{x} \simeq K\mathbf{X}$, $u = fX/Z + c_x$.
- Epipolar constraint: $\mathbf{x}_2^\top F\mathbf{x}_1 = 0$; $F = K^{-\top}[\mathbf{t}]_\times RK^{-1}$.
- Sampson: $d_S = (\mathbf{x}_2^\top F\mathbf{x}_1)^2 / (\ldots 4\ \text{terms}\ldots)$, px².
- Threshold: $3.84\sigma^2 = 0.96$ px² for σ = 0.5 px (picked: 1.0).
- Car in front: $1/\hat Z = (1/Z)(1 - v_o/v_c)$.
- Depth from motion: $\mathbf{x}_2 \simeq K(RK^{-1}\mathbf{x}_1 + \rho\hat{\mathbf{t}})$, $\rho = |\mathbf{t}|/Z$.
- Stereo: $Z = fb/d$; inverse-depth noise $\sigma_d/(fb) \approx 0.0013$ m⁻¹.

Settings: KLT 21x21 window, 3 pyramid levels, FB check 1 px, up to 1500 corners on an 8x4 grid ·
MAGSAC++ 1 px · homography if median flow < 0.5 px · persistence 5 frames (3 of 4 pairs) ·
grouping 30 px / 2 px flow / 3 points · depth test gap 4, κ = 8 combined (6 alone) · SGBM 128
disparities, block 5 · static < 0.5 m/s, moving > 0.75 m/s · lead: < 2 m sideways, 0-40 m
ahead, heading within 20°.

Numbers: baseline F1 0.36 (P 0.61, R 0.25) → combined F1 0.63 (P 0.66, R 0.61) · baseline recall
stopped 0.73, driving 0.05-0.15 · lead depth-only 91% detected near matched speed, epipolar 0%
below 0.9 · mismatches flagged 88% → 47% · static false alarms 0.7% → 1.9% · 21 sequences,
8008 frames, 3.34 M test points, 6.8% moving.
