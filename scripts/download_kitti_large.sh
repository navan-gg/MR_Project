#!/usr/bin/env bash
# Download the large KITTI tracking archives and unpack them next to the small ones.
# Usage: bash scripts/download_kitti_large.sh <target_dir> [left|right|velodyne|all]
#   target_dir: where to store the zips/unpacked data (e.g. an external drive)
# Sizes: left 15.8 GB, right 15.1 GB, velodyne 36.8 GB (each needs about twice that while unzipping).
# Afterwards, link it into the project, e.g.:
#   ln -s <target_dir>/training/image_02 data/kitti_tracking/training/image_02
set -euo pipefail
target="${1:?target dir}"
what="${2:-left}"
base=https://s3.eu-central-1.amazonaws.com/avg-kitti
case "$what" in
  left) files=(data_tracking_image_2) ;;
  right) files=(data_tracking_image_3) ;;
  velodyne) files=(data_tracking_velodyne) ;;
  all) files=(data_tracking_image_2 data_tracking_image_3 data_tracking_velodyne) ;;
  *) echo "unknown: $what"; exit 1 ;;
esac
mkdir -p "$target"
cd "$target"
for f in "${files[@]}"; do
  echo "== $f"
  curl -L -C - -o "$f.zip" "$base/$f.zip"   # -C - resumes if interrupted
  unzip -q -n "$f.zip"
  echo "unpacked $f; you can delete $f.zip to save space"
done
