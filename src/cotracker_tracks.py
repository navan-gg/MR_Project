"""CoTracker3 point tracks in the same form as tracking.Tracker: per frame (ids, pts).

CoTracker3 (Karaev et al., 2024) tracks many points jointly over a window of frames with a
transformer, so it can follow points through blur and low texture where KLT gives up. We run the
offline model on overlapping clips of CLIP frames that start every STEP frames:
  - the queries of a clip are the surviving tracks of the previous clip at its first frame (same
    ids, so tracks continue across clips) plus new Shi-Tomasi corners where coverage is thin,
    from the same detector and point budget as the KLT tracker;
  - only the first STEP+1 frames of each clip are kept; the rest is look-ahead context;
  - a track ends at the first frame where visibility * confidence < VIS_THR or it leaves the
    image, as a KLT track ends when the forward-backward check fails.
The code and checkpoint live outside the repo (MR_COTRACKER, default on the SSD).
"""
import os
import sys

import cv2
import numpy as np
import torch
import torch.nn.functional as F

from tracking import Tracker

COTRACKER_DIR = os.environ.get("MR_COTRACKER", "/media/navanshu/crucial/MR_project/co-tracker")
CKPT = os.path.join(COTRACKER_DIR, "checkpoints", "scaled_offline.pth")
CLIP, STEP = 24, 8   # chosen on 120 frames of seq 5: step 16 leaves too few points per frame
VIS_THR = 0.6        # same rule as CoTracker's own online predictor (vis * conf > 0.6)
RES = (384, 512)     # model input (H, W), the training resolution; 384x1248 was no better on seq 5
# to_do item 3 (opt-in): refine every step with KLT at full resolution, started from CoTracker's
# prediction, and end a track where KLT's forward-backward check fails (MR_COTRACKER_REFINE=1)
REFINE = os.environ.get("MR_COTRACKER_REFINE", "0") == "1"


def load_model(device="cuda"):
    sys.path.insert(0, COTRACKER_DIR)
    from cotracker.models.build_cotracker import build_cotracker
    model = build_cotracker(CKPT, offline=True, window_len=60, v2=False)
    return model.to(device).eval()


class CoTracker:
    def __init__(self, model, res=RES, clip=CLIP, step=STEP, vis_thr=VIS_THR, **det_kw):
        self.model = model
        self.res = res
        self.clip, self.step, self.vis_thr = clip, step, vis_thr
        self.det = Tracker(**det_kw)  # only its corner detector (grid, budget, spacing) is used
        self.device = next(model.parameters()).device
        self.model.model_resolution = res  # used to normalise the relative motion embedding

    @torch.no_grad()
    def _model_split(self, v, qq):
        """Run the model on all queries; only if the GPU runs out of memory (8 GB cards), split
        the queries in halves and run them separately (points are then tracked jointly only with
        the points of their half)."""
        try:
            with torch.autocast("cuda", dtype=torch.bfloat16):
                tr, vis, conf, _ = self.model(video=v, queries=qq, iters=6)
            return tr, vis, conf
        except torch.OutOfMemoryError:
            pass
        except RuntimeError as e:  # torch.AcceleratorError on some builds
            if "out of memory" not in str(e):
                raise
        torch.cuda.empty_cache()
        if qq.shape[1] < 2:
            raise RuntimeError("CoTracker: out of GPU memory with a single query")
        h = qq.shape[1] // 2
        parts = [self._model_split(v, qq[:, :h]), self._model_split(v, qq[:, h:])]
        return tuple(torch.cat([p[i] for p in parts], dim=2) for i in range(3))

    @torch.no_grad()
    def _run(self, frames, q):
        """frames: list of HxWx3 uint8 RGB; q: (N,2) query pixels at frame 0.
        Returns tracks (T,N,2) in pixels and a score (T,N) = visibility * confidence."""
        H, W = frames[0].shape[:2]
        v = torch.from_numpy(np.stack(frames)).to(self.device).permute(0, 3, 1, 2).float()
        v = F.interpolate(v, self.res, mode="bilinear", align_corners=True)[None]
        sx, sy = (self.res[1] - 1) / (W - 1), (self.res[0] - 1) / (H - 1)
        qq = torch.zeros((1, len(q), 3), device=self.device)
        qq[0, :, 1] = torch.from_numpy(q[:, 0]).to(self.device) * sx
        qq[0, :, 2] = torch.from_numpy(q[:, 1]).to(self.device) * sy
        tr, vis, conf = self._model_split(v, qq)
        tr = tr[0].float().cpu().numpy()
        tr[..., 0] /= sx
        tr[..., 1] /= sy
        tr[0] = q  # the query frame is exact
        score = (vis[0].float() * conf[0].float()).cpu().numpy()
        score[0] = 1.0
        return tr, score

    def refine(self, gray, tr, alive, t0, t1):
        """KLT refinement of tr[t0+1..t1] (rows of this clip): frame t-1 -> t from the refined
        position at t-1, initialised at CoTracker's position at t, with the forward-backward
        check of the KLT tracker. Updates tr and alive in place."""
        from tracking import LK
        for t in range(t0 + 1, t1 + 1):
            a = np.flatnonzero(alive[t])
            if not len(a):
                continue
            prev, cur = gray(t - 1), gray(t)
            p0 = tr[t - 1, a].astype(np.float32).reshape(-1, 1, 2)
            init = tr[t, a].astype(np.float32).reshape(-1, 1, 2).copy()
            p1, st1, _ = cv2.calcOpticalFlowPyrLK(prev, cur, p0, init, flags=cv2.OPTFLOW_USE_INITIAL_FLOW, **LK)
            pb, st0, _ = cv2.calcOpticalFlowPyrLK(cur, prev, p1, None, **LK)
            fb = np.linalg.norm((pb - p0).reshape(-1, 2), axis=1)
            ok = (st1.ravel() == 1) & (st0.ravel() == 1) & (fb < self.det.fb_thresh)
            tr[t, a[ok]] = p1.reshape(-1, 2)[ok]
            dead = a[~ok]
            alive[t:, dead] = False

    def track(self, load_rgb, load_gray, n):
        """load_rgb(f), load_gray(f): frame loaders; returns a list of (ids, pts) per frame."""
        out = [None] * n
        ids = np.zeros(0, np.int64)
        pts = np.zeros((0, 2), np.float32)
        next_id = 0
        cache = {}

        def rgb(f):
            if f not in cache:
                cache[f] = load_rgb(f)
            return cache[f]

        s = 0
        while True:
            new = self.det._detect(load_gray(s), pts)
            ids = np.r_[ids, np.arange(next_id, next_id + len(new))]
            pts = np.concatenate([pts, new]).astype(np.float32)
            next_id += len(new)
            e = min(s + self.clip, n)
            if e - s < 2 or len(pts) == 0:
                out[s] = (ids.copy(), pts.copy())
                for f in range(s + 1, n):
                    out[f] = (np.zeros(0, np.int64), np.zeros((0, 2), np.float32))
                break
            tr, score = self._run([rgb(f) for f in range(s, e)], pts)
            H, W = cache[s].shape[:2]
            ok = (score > self.vis_thr) & (tr[..., 0] >= 0) & (tr[..., 0] < W - 1) \
                & (tr[..., 1] >= 0) & (tr[..., 1] < H - 1)
            alive = np.cumprod(ok, axis=0).astype(bool)  # once lost, a track stays dead
            last = min(s + self.step, e - 1)
            if REFINE:
                gcache = {}

                def gray(t, s=s, gcache=gcache):
                    if t not in gcache:
                        gcache[t] = load_gray(s + t)
                    return gcache[t]
                self.refine(gray, tr, alive, 0, last - s)
            for t in range(last - s + 1):
                a = alive[t]
                out[s + t] = (ids[a].copy(), tr[t, a].astype(np.float32))
            for f in list(cache):
                if f < last:
                    del cache[f]
            if last >= n - 1:
                break
            a = alive[last - s]
            ids, pts = ids[a], tr[last - s, a].astype(np.float32)
            s = last
        return out


def bgr2rgb(img):
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
