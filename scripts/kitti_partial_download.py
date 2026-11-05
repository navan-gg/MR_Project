#!/usr/bin/env python3
"""Extract selected members of a remote KITTI zip using HTTP range requests.

Only the files we need (e.g. training images) are transferred, so the archive
itself is never stored on disk. Uses the standard library only.

Example:
  python3 scripts/kitti_partial_download.py data_tracking_image_2 \
      /media/navanshu/crucial/MR_project/kitti_tracking --prefix training/ --workers 8
"""
import argparse
import io
import os
import sys
import threading
import urllib.request
import zipfile
from concurrent.futures import ThreadPoolExecutor, as_completed

BASE = "https://s3.eu-central-1.amazonaws.com/avg-kitti/"


class HTTPRangeFile(io.RawIOBase):
    def __init__(self, url):
        self.url = url
        req = urllib.request.Request(url, method="HEAD")
        with urllib.request.urlopen(req, timeout=60) as r:
            self.size = int(r.headers["Content-Length"])
        self.pos = 0

    def seekable(self):
        return True

    def readable(self):
        return True

    def tell(self):
        return self.pos

    def seek(self, offset, whence=io.SEEK_SET):
        if whence == io.SEEK_SET:
            self.pos = offset
        elif whence == io.SEEK_CUR:
            self.pos += offset
        else:
            self.pos = self.size + offset
        return self.pos

    def readinto(self, b):
        if self.pos >= self.size:
            return 0
        end = min(self.pos + len(b), self.size) - 1
        for attempt in range(8):
            try:
                req = urllib.request.Request(self.url, headers={"Range": f"bytes={self.pos}-{end}"})
                with urllib.request.urlopen(req, timeout=120) as r:
                    data = r.read()
                break
            except Exception as e:  # network hiccup: retry
                if attempt == 7:
                    raise
                print(f"retry {self.pos}: {e}", file=sys.stderr)
        n = len(data)
        b[:n] = data
        self.pos += n
        return n


def open_zip(url):
    return zipfile.ZipFile(io.BufferedReader(HTTPRangeFile(url), buffer_size=4 << 20))


_local = threading.local()


def extract_one(url, info, out_dir):
    target = os.path.join(out_dir, info.filename)
    if os.path.exists(target) and os.path.getsize(target) == info.file_size:
        return 0
    if not hasattr(_local, "zf"):
        _local.zf = open_zip(url)
    os.makedirs(os.path.dirname(target), exist_ok=True)
    tmp = target + ".part"
    with _local.zf.open(info.filename) as src, open(tmp, "wb") as dst:
        dst.write(src.read())
    os.replace(tmp, target)
    return info.file_size


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("archive", help="e.g. data_tracking_image_2")
    ap.add_argument("out_dir")
    ap.add_argument("--prefix", default="training/")
    ap.add_argument("--sequences", default="", help="comma list like 0005,0010 (default: all)")
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()

    url = BASE + args.archive + ".zip"
    zf = open_zip(url)
    members = [i for i in zf.infolist() if i.filename.startswith(args.prefix) and not i.is_dir()]
    if args.sequences:
        seqs = set(args.sequences.split(","))
        members = [i for i in members if any(f"/{s}/" in i.filename or f"/{s}." in i.filename for s in seqs)]
    total = sum(i.file_size for i in members)
    print(f"{len(members)} files, {total / 1e9:.2f} GB", flush=True)

    done = 0
    with ThreadPoolExecutor(args.workers) as ex:
        futs = [ex.submit(extract_one, url, i, args.out_dir) for i in members]
        for k, f in enumerate(as_completed(futs), 1):
            done += f.result()
            if k % 200 == 0 or k == len(futs):
                print(f"{k}/{len(futs)} files, {done / 1e9:.2f} GB", flush=True)


if __name__ == "__main__":
    main()
