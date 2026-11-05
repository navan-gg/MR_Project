"""Loading KITTI tracking data: calibration, labels, OXTS poses and images."""
import os
from dataclasses import dataclass

import cv2
import numpy as np

DATA_ROOT = os.environ.get("KITTI_TRACKING", "/media/navanshu/crucial/MR_project/kitti_tracking")
SMALL_ROOT = os.path.join(os.path.dirname(__file__), "..", "data", "kitti_tracking")
FPS = 10.0


def _root_with(sub):
    for r in (DATA_ROOT, SMALL_ROOT):
        if os.path.exists(os.path.join(r, "training", sub)):
            return r
    raise FileNotFoundError(sub)


@dataclass
class Calib:
    P2: np.ndarray       # 3x4, rectified left colour camera
    P3: np.ndarray       # 3x4, rectified right colour camera
    R_rect: np.ndarray   # 4x4
    T_velo_cam: np.ndarray  # 4x4, velodyne -> camera 0 (unrectified)
    T_imu_velo: np.ndarray  # 4x4, imu -> velodyne

    @property
    def K(self):
        return self.P2[:, :3]

    @property
    def baseline(self):
        # distance between left and right colour cameras (m)
        return (self.P2[0, 3] - self.P3[0, 3]) / self.P2[0, 0]

    @property
    def T_imu_rect(self):
        """IMU -> rectified camera-0 coordinates (the frame the labels live in)."""
        return self.R_rect @ self.T_velo_cam @ self.T_imu_velo

    @property
    def cam2_offset(self):
        """Position of camera 2 centre in rectified camera-0 coordinates."""
        return np.array([-self.P2[0, 3] / self.P2[0, 0], 0.0, 0.0])


def _to4(m):
    out = np.eye(4)
    out[: m.shape[0], : m.shape[1]] = m
    return out


def load_calib(seq):
    path = os.path.join(_root_with("calib"), "training", "calib", f"{seq:04d}.txt")
    vals = {}
    for line in open(path):
        parts = line.replace(":", " ").split()
        if parts:
            vals[parts[0]] = np.array([float(v) for v in parts[1:]])
    return Calib(
        P2=vals["P2"].reshape(3, 4),
        P3=vals["P3"].reshape(3, 4),
        R_rect=_to4(vals["R_rect"].reshape(3, 3)),
        T_velo_cam=_to4(vals["Tr_velo_cam"].reshape(3, 4)),
        T_imu_velo=_to4(vals["Tr_imu_velo"].reshape(3, 4)),
    )


@dataclass
class Obj:
    frame: int
    track_id: int
    type: str
    truncated: int
    occluded: int
    bbox: np.ndarray   # x1 y1 x2 y2
    dims: np.ndarray   # h w l
    loc: np.ndarray    # x y z (bottom centre, rectified cam-0 coords)
    ry: float


def load_labels(seq):
    path = os.path.join(_root_with("label_02"), "training", "label_02", f"{seq:04d}.txt")
    objs = []
    for line in open(path):
        t = line.split()
        objs.append(Obj(
            frame=int(t[0]), track_id=int(t[1]), type=t[2],
            truncated=int(float(t[3])), occluded=int(float(t[4])),
            bbox=np.array([float(v) for v in t[6:10]]),
            dims=np.array([float(v) for v in t[10:13]]),
            loc=np.array([float(v) for v in t[13:16]]),
            ry=float(t[16]),
        ))
    by_frame = {}
    for o in objs:
        by_frame.setdefault(o.frame, []).append(o)
    return by_frame


def load_oxts(seq):
    path = os.path.join(_root_with("oxts"), "training", "oxts", f"{seq:04d}.txt")
    return np.array([[float(v) for v in line.split()] for line in open(path)])


def oxts_poses(oxts):
    """IMU-to-world poses (4x4) following the KITTI raw devkit (Mercator projection)."""
    er = 6378137.0
    scale = np.cos(np.deg2rad(oxts[0, 0]))
    poses = []
    for lat, lon, alt, roll, pitch, yaw in oxts[:, :6]:
        tx = scale * lon * np.pi * er / 180.0
        ty = scale * er * np.log(np.tan((90.0 + lat) * np.pi / 360.0))
        cr, sr = np.cos(roll), np.sin(roll)
        cp, sp = np.cos(pitch), np.sin(pitch)
        cy, sy = np.cos(yaw), np.sin(yaw)
        Rx = np.array([[1, 0, 0], [0, cr, -sr], [0, sr, cr]])
        Ry = np.array([[cp, 0, sp], [0, 1, 0], [-sp, 0, cp]])
        Rz = np.array([[cy, -sy, 0], [sy, cy, 0], [0, 0, 1]])
        T = np.eye(4)
        T[:3, :3] = Rz @ Ry @ Rx
        T[:3, 3] = [tx, ty, alt]
        poses.append(T)
    return np.array(poses)


def camera_poses(seq, calib=None):
    """Rectified camera-0 -> world poses for every frame."""
    calib = calib or load_calib(seq)
    T_w_imu = oxts_poses(load_oxts(seq))
    T_rect_imu = calib.T_imu_rect
    return T_w_imu @ np.linalg.inv(T_rect_imu)


def ego_speed(seq):
    """Ego speed in m/s from OXTS forward/left velocity."""
    ox = load_oxts(seq)
    return np.hypot(ox[:, 8], ox[:, 9])


def n_frames(seq):
    d = os.path.join(DATA_ROOT, "training", "image_02", f"{seq:04d}")
    return len([f for f in os.listdir(d) if f.endswith(".png")])


def load_image(seq, frame, cam=2, gray=True):
    d = os.path.join(DATA_ROOT, "training", f"image_0{cam}", f"{seq:04d}", f"{frame:06d}.png")
    img = cv2.imread(d, cv2.IMREAD_GRAYSCALE if gray else cv2.IMREAD_COLOR)
    if img is None:
        raise FileNotFoundError(d)
    return img
