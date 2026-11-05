# Resources

## Datasets
- KITTI tracking benchmark: https://www.cvlibs.net/datasets/kitti/eval_tracking.php
  (license CC BY-NC-SA 3.0). Direct files (checked 2026-10-16):
  | file | size | status |
  |---|---|---|
  | `devkit_tracking.zip` | 163 KB | in `data/kitti_tracking/devkit` |
  | `data_tracking_calib.zip` | 90 KB | in `data/kitti_tracking/{training,testing}/calib` |
  | `data_tracking_label_2.zip` | 2.3 MB | in `data/kitti_tracking/training/label_02` |
  | `data_tracking_oxts.zip` | 8.4 MB | in `data/kitti_tracking/{training,testing}/oxts` |
  | `data_tracking_image_2.zip` | 15.8 GB | `scripts/download_kitti_large.sh` |
  | `data_tracking_image_3.zip` | 15.1 GB | `scripts/download_kitti_large.sh` |
  | `data_tracking_velodyne.zip` | 36.8 GB | `scripts/download_kitti_large.sh` |
  All under `https://s3.eu-central-1.amazonaws.com/avg-kitti/<file>`.
- Virtual KITTI 2: https://europe.naverlabs.com/proxy-virtual-worlds-vkitti-2/
  (CC BY-NC-SA 3.0). `textgt` (24 MB) has `bbox.txt` with an `isMoving` flag, `pose.txt`,
  `extrinsic.txt`, `intrinsic.txt`. RGB 7.0 GB, depth 7.6 GB.
- KITTI InstanceMotSeg (moving/static instance labels on KITTI, 12.9k frames):
  https://sites.google.com/view/instancemotseg/ , paper https://arxiv.org/abs/2008.07008.
  Could serve as an independent check on our own labels.
- KITTI-MOD (MODNet): https://arxiv.org/abs/1709.04821

## Tools and docs
- OpenCV USAC / MAGSAC++ in `cv2.findFundamentalMat(..., cv2.USAC_MAGSAC, ...)`:
  https://opencv.org/?p=10070 and an example comparing robust F estimators:
  https://github.com/kerolex/test-robustfundamentalmat-opencv-python
- MAGSAC reference implementation: https://github.com/danini/magsac
- KITTI label format (CVAT's description of it): https://docs.cvat.ai/docs/dataset_management/formats/format-kitti/
- pykitti (raw/odometry loaders, useful for the OXTS-to-pose code): https://github.com/utiasSTARS/pykitti
- Trifocal tensor background: https://en.wikipedia.org/wiki/Trifocal_tensor
- CVAT (annotation, interpolated box tracks, MOT export):
  https://docs.cvat.ai/docs/dataset_management/formats/format-mot/
- CARLA (stretch only): https://carla.readthedocs.io/en/0.9.16/start_quickstart/
  (Ubuntu 20.04/22.04 officially, Python up to 3.12, ~20 GB, 8 GB GPU recommended)

## RealSense D455
- apt install on Ubuntu 24.04 (use `librealsense2-utils` and `librealsense2-dev`; skip `-dkms`):
  https://docs.ros.org/en/jazzy/p/librealsense2/doc/installation.html
- RSUSB backend (no kernel patch), pip wheel: https://iqr.cs.yale.edu/docs/computer-vision/intel-realsense.html
- `pyrealsense2` on PyPI (cp312 wheel available, 2.59.x): https://pypi.org/project/pyrealsense2/
- Getting started with the D455: https://resources.mouser.com/input-stream/getting-started-with-the-realsense-d455
- Align depth to colour (forum thread with code): https://support.realsenseai.com/hc/en-us/community/posts/360037076293/comments/360009351453

## Papers
In `papers/`:
- Fanani, Ochs, Mester, "Detecting parallel-moving objects in the monocular case employing CNN
  depth maps", ECCV Workshops 2018.
- Yang and Ramanan, "Learning to segment rigid motions from two frames", CVPR 2021 (RigidMask);
  code: https://github.com/gengshan-y/rigidmask
- Cabon, Murray, Humenberger, "Virtual KITTI 2", arXiv 2020.
- Siam et al., "MODNet", ITSC 2018.
- Mohamed et al., "Monocular Instance Motion Segmentation for Autonomous Driving: KITTI
  InstanceMotSeg Dataset and Multi-task Baseline", 2020/21.
- Geiger, Lenz, Stiller, Urtasun, "Vision meets robotics: The KITTI dataset", IJRR 2013.

Not downloaded (no free PDF found, use the library / IEEE Xplore):
- Kundu, Krishna, Sivaswamy, IROS 2009: https://robotics.iiit.ac.in/publications/2009/Kundu_Moving-Object-Detection
- Argyros, Trahanias, Orphanoudakis, IROS 1996 (stereo vs motion depth consistency).
- Dey, Reilly, Saleemi, Shah, "Detection of independently moving objects in non-planar scenes
  via multi-frame monocular epipolar constraint", ECCV 2012.
- Hartley and Zisserman, *Multiple View Geometry in Computer Vision*, 2nd ed. (the book).
