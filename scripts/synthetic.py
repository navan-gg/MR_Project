#!/usr/bin/env python3
"""Synthetic check of the car-in-front theory.

A camera with KITTI intrinsics drives forward at v_c; a lead vehicle (points on its rear and
sides) drives ahead in the same lane at v_o; static points fill the rest of the scene.
We add tracking noise and stereo noise, estimate F with MAGSAC++ and run the same
inverse-depth test as on KITTI. Outputs:
  results/synthetic_depth.pdf : apparent inverse depth vs v_o/v_c (simulation vs Eq. 2) and
                                Sampson distance of lead points
  results/synthetic_detect.pdf: detection rate of lead points by the depth test vs v_o/v_c
                                for several distances and frame gaps
  results/synthetic_trifocal.pdf: three-view transfer error of lead points vs relative
                                acceleration (zero at constant velocity)
"""
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
import geometry as G  # noqa: E402

OUT = os.environ.get("MR_RESULTS", os.path.join(os.path.dirname(__file__), "..", "results"))
K = np.array([[721.5, 0, 609.6], [0, 721.5, 172.9], [0, 0, 1.0]])
W, H = 1242, 375
FB = 721.5 * 0.54
DT = 0.1
SIG_PX, SIG_D = 0.5, 0.5


def project(X):
    x = X @ K.T
    return x[:, :2] / x[:, 2:3]


def scene(rng, n_static=1500):
    """Static points (cam coords at t=0, y down) and lead-vehicle template (relative to its centre)."""
    Z = rng.uniform(5, 80, n_static)
    X = rng.uniform(-1, 1, n_static) * Z * 0.8
    Y = rng.uniform(-0.3, 0.25, n_static) * Z * 0.6 + 0.8
    S = np.c_[X, Y, Z]
    # lead vehicle: rear face + a bit of the sides (1.8 m wide, 1.5 m tall, 4 m long)
    m = 250
    rear = np.c_[rng.uniform(-0.9, 0.9, m), rng.uniform(-0.75, 0.75, m), np.zeros(m)]
    side = np.c_[np.sign(rng.uniform(-1, 1, m // 2)) * 0.9, rng.uniform(-0.75, 0.75, m // 2),
                 rng.uniform(0, 4, m // 2)]
    return S, np.r_[rear, side]


def visible(x, X):
    return (X[:, 2] > 1) & (x[:, 0] > 0) & (x[:, 0] < W) & (x[:, 1] > 0) & (x[:, 1] < H)


def run_pair(rng, vc, vo, Z0, gap, rot_deg=0.0):
    """Returns per-lead-point (apparent rho*Z, z-score) and lead Sampson distances."""
    S, Ltpl = scene(rng)
    L0 = Ltpl + [0, 0.85, Z0]                      # lead centre ~1 m below camera height line
    dt = gap * DT
    # camera moves forward by vc*dt (and optionally yaws); points move the opposite way
    a = np.deg2rad(rot_deg)
    R = np.array([[np.cos(a), 0, np.sin(a)], [0, 1, 0], [-np.sin(a), 0, np.cos(a)]])
    t_cam = np.array([0, 0, vc * dt])
    S1 = (S - t_cam) @ R.T
    L1 = (L0 + [0, 0, vo * dt] - t_cam) @ R.T
    X0, X1 = np.r_[S, L0], np.r_[S1, L1]
    is_lead = np.r_[np.zeros(len(S), bool), np.ones(len(L0), bool)]
    x0, x1 = project(X0), project(X1)
    vis = visible(x0, X0) & visible(x1, X1)
    x0 = x0[vis] + rng.normal(0, SIG_PX, (vis.sum(), 2))
    x1 = x1[vis] + rng.normal(0, SIG_PX, (vis.sum(), 2))
    Ztrue, lead = X0[vis, 2], is_lead[vis]
    # stereo depth with disparity noise
    disp = FB / Ztrue + rng.normal(0, SIG_D, len(Ztrue))
    Zs = np.where(disp > 0.5, FB / np.maximum(disp, 1e-6), np.nan)
    est = G.estimate_motion(x0, x1)
    out = dict(samp_lead=est["residual"][lead], ratio_rhoZ=None, z=None)
    if est["kind"] != "F":
        return out
    Rr, tr = G.pose_from_F(est["model"], K, x0, x1, est["inliers"])
    rho, se = G.inverse_depth_from_motion(K, Rr, tr, x0, x1)
    ok = est["inliers"] & np.isfinite(Zs) & (Zs < 40) & ~lead
    s = np.median(rho[ok] * Zs[ok])
    zsc = (rho / s - 1 / Zs) / np.sqrt((se * SIG_PX / s) ** 2 + (SIG_D / FB) ** 2)
    out["ratio_rhoZ"] = (rho / s)[lead] * Ztrue[lead]
    out["z"] = np.abs(zsc[lead])
    return out


def trifocal_transfer(rng, vc, vo, Z0, acc_rel, gap=1):
    """Transfer lead points from views 1,2 into view 3 using the true camera matrices
    (triangulate assuming static, reproject). acc_rel: change of the relative speed
    (v_c - v_o) between the two intervals, in m/s."""
    _, Ltpl = scene(rng)
    L0 = Ltpl + [0, 0.85, Z0]
    dt = gap * DT
    rel1 = (vc - vo) * dt                 # lead approaches by this much in interval 1
    rel2 = (vc - vo + acc_rel) * dt       # ... and by this much in interval 2
    C = [np.zeros(3), np.array([0, 0, vc * dt]), np.array([0, 0, 2 * vc * dt])]
    Ls = [L0, L0 + [0, 0, vc * dt - rel1], L0 + [0, 0, 2 * vc * dt - rel1 - rel2]]
    xs = [project(Lk - Ck) + rng.normal(0, SIG_PX, (len(L0), 2)) for Lk, Ck in zip(Ls, C)]
    # triangulate from views 1 and 2 with known (static-world) cameras
    import cv2
    P1 = K @ np.c_[np.eye(3), -C[0]]
    P2 = K @ np.c_[np.eye(3), -C[1]]
    Xh = cv2.triangulatePoints(P1, P2, xs[0].T, xs[1].T)
    X = (Xh[:3] / Xh[3]).T
    # keep the homogeneous point: a lead car pulling away triangulates 'behind' the camera or
    # at infinity, and the transfer is still well defined
    Xh3 = np.r_[Xh[:3] - C[2][:, None] * Xh[3], Xh[3:4]]
    x3h = K @ Xh3[:3]
    x3 = (x3h[:2] / x3h[2]).T
    err = np.linalg.norm(x3 - xs[2], axis=1)
    good = np.isfinite(err)
    return np.median(err[good]) if good.any() else np.nan


def main():
    os.makedirs(OUT, exist_ok=True)
    rng = np.random.default_rng(0)
    vc = 10.0
    ratios = np.linspace(-0.5, 1.6, 22)

    # 1) apparent inverse depth vs v_o/v_c
    sim, samp = [], []
    for r in ratios:
        o = run_pair(rng, vc, r * vc, 15.0, gap=4)
        sim.append(np.median(o["ratio_rhoZ"]) if o["ratio_rhoZ"] is not None else np.nan)
        samp.append(np.median(o["samp_lead"]))
    fig, ax = plt.subplots(1, 2, figsize=(7.0, 2.6))
    ax[0].plot(ratios, 1 - ratios, "k-", label=r"Eq. 2: $1 - v_o/v_c$")
    ax[0].plot(ratios, sim, "o", ms=4, label="simulation (median)")
    ax[0].axhline(0, color="gray", lw=0.6)
    ax[0].set_xlabel(r"$v_o/v_c$")
    ax[0].set_ylabel(r"$Z / \hat Z$")
    ax[0].legend(fontsize=7)
    ax[0].grid(alpha=0.3)
    ax[1].semilogy(ratios, samp, "o-", ms=4)
    ax[1].axhline(3.84 * SIG_PX ** 2, color="r", ls="--", lw=1, label=r"$\chi^2_1$ 95% threshold")
    ax[1].set_xlabel(r"$v_o/v_c$")
    ax[1].set_ylabel("lead Sampson (px$^2$)")
    ax[1].legend(fontsize=7)
    ax[1].grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "synthetic_depth.pdf"))

    # 2) detection rate of the depth test (|z| > 3) vs ratio, distance and gap
    fig, ax = plt.subplots(figsize=(4.4, 2.8))
    for Z0, gap, st in [(10, 1, "b--"), (10, 4, "b-"), (25, 1, "r--"), (25, 4, "r-")]:
        rate = []
        for r in ratios:
            vals = []
            for _ in range(3):
                o = run_pair(rng, vc, r * vc, Z0, gap)
                if o["z"] is not None:
                    vals.append(np.mean(o["z"] > 3))
            rate.append(np.mean(vals) if vals else np.nan)
        ax.plot(ratios, rate, st, label=f"Z={Z0} m, gap {gap}")
    ax.set_xlabel(r"$v_o/v_c$ ($v_c$ = 10 m/s)")
    ax.set_ylabel("fraction of lead points flagged")
    ax.set_ylim(0, 1.02)
    ax.legend(fontsize=7)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "synthetic_detect.pdf"))

    # 3) trifocal transfer error vs change in relative speed
    accs = np.linspace(-20, 20, 21)      # relative acceleration, m/s^2
    gap = 2
    fig, ax = plt.subplots(figsize=(4.4, 2.6))
    ax.axvspan(-8, 8, color="0.9", label="realistic braking/accel.")
    for r, st in [(0.5, "o-"), (0.9, "s-"), (1.2, "^-")]:
        e = [np.mean([trifocal_transfer(rng, vc, r * vc, 15.0, a * gap * DT, gap=gap)
                      for _ in range(10)]) for a in accs]
        ax.plot(accs, e, st, ms=3, label=f"$v_o/v_c$ = {r}")
    ax.set_xlabel(r"relative acceleration (m/s$^2$), frames 0.2 s apart")
    ax.set_ylabel("transfer error (px)")
    ax.legend(fontsize=7)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "synthetic_trifocal.pdf"))
    np.savez(os.path.join(OUT, "synthetic.npz"), ratios=ratios, sim=sim, samp=samp)
    print("ratios", np.round(ratios, 2))
    print("sim Z/Zhat", np.round(sim, 3))
    print("theory   ", np.round(1 - ratios, 3))
    print("lead sampson", np.round(samp, 3))


if __name__ == "__main__":
    main()
