"""Measured-point-preserving voxel downsampling of a HANGAR-FUSION scan.ply.

    python scripts/downsample_ply.py outputs/b787/scan.ply outputs/b787/scan_3mm.ply --voxel 0.003

For each occupied voxel ONE ORIGINAL MEASURED POINT is kept (no averaging, no
interpolation, no new points): the point from the most accurate sensor
(lowest sensor id: 0 = Zivid) and, among those, the first one in file order.
The input is memory-mapped and processed in chunks, so peak RAM is roughly
13 bytes per input point (voxel keys + indices), not a full copy of the cloud.
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np

DT = np.dtype([("x", "<f4"), ("y", "<f4"), ("z", "<f4"), ("sensor", "u1"), ("capture", "<u4")])
CHUNK = 5_000_000


def open_ply(path):
    with open(path, "rb") as f:
        hdr = b""
        while not hdr.endswith(b"end_header\n"):
            line = f.readline()
            if not line:
                raise ValueError("no PLY header end")
            hdr += line
    text = hdr.decode()
    if "binary_little_endian" not in text or "property uint capture" not in text:
        raise ValueError("expected a HANGAR-FUSION binary PLY (x y z sensor capture)")
    n = int([l for l in text.splitlines() if l.startswith("element vertex")][0].split()[2])
    arr = np.memmap(path, dtype=DT, mode="r", offset=len(hdr), shape=(n,))
    return arr, text


def header(n, comments):
    lines = ["ply", "format binary_little_endian 1.0", *[f"comment {c}" for c in comments],
             f"element vertex {n}", "property float x", "property float y", "property float z",
             "property uchar sensor", "property uint capture", "end_header"]
    return ("\n".join(lines) + "\n").encode()


def downsample(src, dst, voxel, log=print):
    t0 = time.time()
    a, text = open_ply(src)
    n = len(a)
    lo = np.array([np.inf] * 3)
    for i in range(0, n, CHUNK):
        c = a[i:i + CHUNK]
        lo = np.minimum(lo, [c["x"].min(), c["y"].min(), c["z"].min()])
    lo -= voxel
    keys = np.empty(n, np.int64)
    for i in range(0, n, CHUNK):
        c = a[i:i + CHUNK]
        q = np.floor((np.stack([c["x"], c["y"], c["z"]], 1).astype(np.float64) - lo) / voxel).astype(np.int64)
        if q.max() >= 1 << 20:
            raise ValueError("cloud too large for 20-bit voxel indices at this voxel size")
        # 60 bits of voxel index, low 3 bits = sensor id (prefer the most accurate sensor)
        keys[i:i + CHUNK] = (((q[:, 0] << 20 | q[:, 1]) << 20 | q[:, 2]) << 3) | np.minimum(c["sensor"], 7)
    order = np.argsort(keys, kind="stable")
    ks = keys[order] >> 3
    del keys
    first = np.ones(len(ks), bool)
    first[1:] = ks[1:] != ks[:-1]
    keep = np.sort(order[first])
    del order, ks, first
    comments = [l[8:] for l in text.splitlines() if l.startswith("comment ")]
    comments.append(f"voxel-downsampled ({voxel * 1000:g} mm): one original measured point kept per voxel")
    with open(dst, "wb") as f:
        f.write(header(len(keep), comments))
        for i in range(0, len(keep), CHUNK):
            f.write(np.asarray(a[keep[i:i + CHUNK]]).tobytes())
    log(f"{src} -> {dst}: {n:,} -> {len(keep):,} points ({time.time() - t0:.1f} s)")
    return len(keep)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("src")
    ap.add_argument("dst")
    ap.add_argument("--voxel", type=float, default=0.003, help="voxel edge in metres")
    a = ap.parse_args()
    if Path(a.src).resolve() == Path(a.dst).resolve():
        raise SystemExit("refusing to overwrite the input")
    downsample(a.src, a.dst, a.voxel)


if __name__ == "__main__":
    main()
