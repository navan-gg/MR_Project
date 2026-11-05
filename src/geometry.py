"""Two-view geometry: robust F, Sampson distance, homography fallback, oracle F,
and inverse depth from motion parallax."""
import cv2
import numpy as np


def hom(p):
    return np.c_[p, np.ones(len(p))]


def sampson(F, p1, p2):
    """Sampson distance (squared pixels) of correspondences p1 -> p2 under F (x2^T F x1 = 0)."""
    x1, x2 = hom(p1), hom(p2)
    Fx1 = x1 @ F.T
    Ftx2 = x2 @ F
    num = np.sum(x2 * Fx1, axis=1) ** 2
    den = Fx1[:, 0] ** 2 + Fx1[:, 1] ** 2 + Ftx2[:, 0] ** 2 + Ftx2[:, 1] ** 2
    return num / np.maximum(den, 1e-12)


def skew(t):
    return np.array([[0, -t[2], t[1]], [t[2], 0, -t[0]], [-t[1], t[0], 0]])


def oracle_F(K, T_w_c1, T_w_c2, t_cam=None):
    """F between two frames of the same camera from known poses (camera-0 rectified poses),
    for a camera whose projection is K [I | t_cam] in camera-0 coordinates."""
    T_c2_c1 = np.linalg.inv(T_w_c2) @ T_w_c1     # maps points in c1 coords to c2 coords
    R, t = T_c2_c1[:3, :3], T_c2_c1[:3, 3]
    if t_cam is not None:  # shift both frames to the actual camera centre
        t = t + t_cam - R @ t_cam
    E = skew(t) @ R
    Kinv = np.linalg.inv(K)
    F = Kinv.T @ E @ Kinv
    return F / np.linalg.norm(F), R, t


def estimate_motion(p1, p2, thresh=1.0, stationary_px=0.5):
    """Robust two-view model. Returns dict with kind ('F' or 'H'), model, inlier mask, residuals."""
    flow = np.linalg.norm(p2 - p1, axis=1)
    out = {"median_flow": float(np.median(flow)) if len(flow) else 0.0}
    if len(p1) < 15:
        out.update(kind=None, residual=np.full(len(p1), np.nan), inliers=np.zeros(len(p1), bool))
        return out
    if out["median_flow"] < stationary_px:
        # camera (almost) not translating: F is undefined, use a homography instead
        try:
            H, mask = cv2.findHomography(p1, p2, cv2.USAC_MAGSAC, 2.0, maxIters=5000, confidence=0.999)
        except cv2.error:  # rare degenerate configurations inside USAC
            H, mask = cv2.findHomography(p1, p2, cv2.RANSAC, 2.0, maxIters=5000, confidence=0.999)
        if H is None:
            out.update(kind=None, residual=np.full(len(p1), np.nan), inliers=np.zeros(len(p1), bool))
            return out
        pr = hom(p1) @ H.T
        pr = pr[:, :2] / pr[:, 2:3]
        out.update(kind="H", model=H, inliers=mask.ravel().astype(bool),
                   residual=np.sum((pr - p2) ** 2, axis=1))
        return out
    try:
        F, mask = cv2.findFundamentalMat(p1, p2, cv2.USAC_MAGSAC, thresh, 0.999, 10000)
    except cv2.error:  # rare degenerate configurations inside USAC: fall back to RANSAC
        F, mask = cv2.findFundamentalMat(p1, p2, cv2.FM_RANSAC, thresh, 0.999, 10000)
    if F is None or F.shape != (3, 3):
        out.update(kind=None, residual=np.full(len(p1), np.nan), inliers=np.zeros(len(p1), bool))
        return out
    inl = mask.ravel().astype(bool)
    if inl.sum() >= 8:  # refine on inliers with the normalised 8-point algorithm
        F8, _ = cv2.findFundamentalMat(p1[inl], p2[inl], cv2.FM_8POINT)
        if F8 is not None and F8.shape == (3, 3):
            F = F8
    out.update(kind="F", model=F, inliers=inl, residual=sampson(F, p1, p2))
    return out


def inverse_depth_from_motion(K, R, t, p1, p2):
    """Per-point inverse depth rho (in units of |t|^-1) such that x2 ~ K (R K^-1 x1 + rho t).
    Linear least squares in rho; returns rho and its standard error per unit pixel noise.
    rho ~ 0 for points at infinity (no parallax), rho < 0 means 'behind the camera'."""
    Kinv = np.linalg.inv(K)
    a = (hom(p1) @ Kinv.T) @ R.T @ K.T     # K R K^-1 x1
    b = K @ t                              # K t
    u = np.stack([p2[:, 0] * b[2] - b[0], p2[:, 1] * b[2] - b[1]], axis=1)
    v = np.stack([a[:, 0] - p2[:, 0] * a[:, 2], a[:, 1] - p2[:, 1] * a[:, 2]], axis=1)
    uu = np.sum(u * u, axis=1)
    rho = np.sum(u * v, axis=1) / np.maximum(uu, 1e-12)
    # first-order error: equations are scaled by (a3 + rho b3) ~ depth term
    scale = np.abs(a[:, 2] + rho * b[2])
    se = scale / np.sqrt(np.maximum(uu, 1e-12))
    return rho, se


def pose_from_F(F, K, p1, p2, inliers):
    E = K.T @ F @ K
    _, R, t, _ = cv2.recoverPose(E, p1[inliers], p2[inliers], K)
    return R, t.ravel()
