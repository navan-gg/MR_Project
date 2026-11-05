"""KLT feature tracking with a forward-backward check and grid-based replenishment."""
import cv2
import numpy as np

LK = dict(winSize=(21, 21), maxLevel=3,
          criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 30, 0.01))


class Tracker:
    def __init__(self, max_points=1500, grid=(8, 4), min_dist=8, fb_thresh=1.0, quality=0.01):
        self.max_points = max_points
        self.grid = grid
        self.min_dist = min_dist
        self.fb_thresh = fb_thresh
        self.quality = quality
        self.next_id = 0
        self.prev = None
        self.ids = np.zeros(0, int)
        self.pts = np.zeros((0, 2), np.float32)

    def _detect(self, img, existing):
        h, w = img.shape
        gx, gy = self.grid
        per_cell = max(1, self.max_points // (gx * gy))
        mask = np.full((h, w), 255, np.uint8)
        for x, y in existing.astype(int):
            cv2.circle(mask, (int(x), int(y)), self.min_dist, 0, -1)
        new = []
        for i in range(gx):
            for j in range(gy):
                x0, x1 = i * w // gx, (i + 1) * w // gx
                y0, y1 = j * h // gy, (j + 1) * h // gy
                have = np.sum((existing[:, 0] >= x0) & (existing[:, 0] < x1) &
                              (existing[:, 1] >= y0) & (existing[:, 1] < y1))
                want = per_cell - have
                if want <= 0:
                    continue
                c = cv2.goodFeaturesToTrack(img[y0:y1, x0:x1], want, self.quality, self.min_dist,
                                            mask=mask[y0:y1, x0:x1])
                if c is not None:
                    new.append(c.reshape(-1, 2) + [x0, y0])
        return np.concatenate(new).astype(np.float32) if new else np.zeros((0, 2), np.float32)

    def step(self, img):
        """Track into `img`; returns (ids, pts) of all points alive in this frame."""
        if self.prev is not None and len(self.pts):
            p1, st1, _ = cv2.calcOpticalFlowPyrLK(self.prev, img, self.pts, None, **LK)
            p0, st0, _ = cv2.calcOpticalFlowPyrLK(img, self.prev, p1, None, **LK)
            fb = np.linalg.norm(p0 - self.pts, axis=1)
            h, w = img.shape
            ok = (st1.ravel() == 1) & (st0.ravel() == 1) & (fb < self.fb_thresh)
            ok &= (p1[:, 0] >= 0) & (p1[:, 0] < w - 1) & (p1[:, 1] >= 0) & (p1[:, 1] < h - 1)
            self.ids, self.pts = self.ids[ok], p1[ok]
        new = self._detect(img, self.pts)
        if len(new):
            self.ids = np.concatenate([self.ids, np.arange(self.next_id, self.next_id + len(new))])
            self.pts = np.concatenate([self.pts, new])
            self.next_id += len(new)
        self.prev = img
        return self.ids.copy(), self.pts.copy()
