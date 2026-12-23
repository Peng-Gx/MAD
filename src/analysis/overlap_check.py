"""Frame-level overlap check between the KITTI Raw adaptation list and KITTI 2015.

Reviewer 3, major 3 asks whether the KITTI Raw images used for adaptation overlap
with the KITTI 2015 images used for evaluation. Paths cannot answer this: KITTI
2015 names are anonymised (000000_10.png), so image content is compared.

Method: images are downsampled to 64x192 grayscale and compared by mean squared
error. Identical frames (re-encoded) give MSE near 0; different frames of the
same drive give MSE in the tens to hundreds. For every KITTI 2015 image the
closest KITTI Raw frame is reported together with its drive, so overlapping
drives can be excluded from adaptation if needed.

A perceptual hash was tried first and rejected: 8x8 difference hashes collide
between different frames of the same drive (several KITTI 2015 images matched
the same Raw frame), which makes hash distance unusable as evidence here.

Usage:
  python src/analysis/overlap_check.py \
    --a_list data/filenames/kitti1215/kitti15_train_all.txt --a_root $SCENEFLOW/kitti15 \
    --b_list data/filenames/kitti_raw/eigen_train_files_sub10.txt --b_root $KITTI_RAW \
    --output results/analysis/overlap_kitti2015_vs_raw.csv
"""
import argparse
import csv
import os
from collections import Counter

import numpy as np
from PIL import Image

H, W = 64, 192


def load_gray(path):
    return np.asarray(Image.open(path).convert("L").resize((W, H), Image.BILINEAR), dtype=np.float32)


def read_first_column(path):
    rows = []
    for line in open(path):
        parts = line.split()
        if parts:
            rows.append(parts[0])
    return rows


def drive_of(rel, root):
    """KITTI Raw path -> drive id (2011_09_26_drive_0011), else the relative dir."""
    parts = rel.split("/")
    for p in parts:
        if "_drive_" in p:
            return p
    return os.path.dirname(rel)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--a_list", required=True, help="KITTI 2015 list (eval images)")
    ap.add_argument("--a_root", required=True)
    ap.add_argument("--b_list", required=True, help="KITTI Raw adaptation list")
    ap.add_argument("--b_root", required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--dup_mse", type=float, default=5.0,
                    help="MSE below which two frames are treated as the same frame")
    args = ap.parse_args()

    a_files = read_first_column(args.a_list)
    b_files = read_first_column(args.b_list)
    print(f"A (KITTI 2015): {len(a_files)}   B (KITTI Raw): {len(b_files)}")

    b = np.stack([load_gray(os.path.join(args.b_root, r)).ravel() for r in b_files])
    bn = (b * b).sum(axis=1)
    print(f"loaded B: {b.shape}")

    rows = []
    for rel in a_files:
        a = load_gray(os.path.join(args.a_root, rel)).ravel()
        # ||a-b||^2 = ||a||^2 + ||b||^2 - 2 a.b
        mse = ((a * a).sum() + bn - 2.0 * (b @ a)) / a.size
        j = int(mse.argmin())
        rows.append({"a_image": rel, "b_image": b_files[j], "drive": drive_of(b_files[j], args.b_root),
                     "min_mse": float(mse[j]),
                     "n_dup": int((mse < args.dup_mse).sum())})

    os.makedirs(os.path.dirname(args.output), exist_ok=True)
    with open(args.output, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    mse = np.array([r["min_mse"] for r in rows])
    dups = [r for r in rows if r["min_mse"] < args.dup_mse]
    print(f"min-MSE distribution: median {np.median(mse):.1f}, p10 {np.percentile(mse, 10):.1f}, "
          f"min {mse.min():.2f}")
    print(f"A images with a near-identical B frame (MSE < {args.dup_mse}): {len(dups)} / {len(rows)}")
    print("drives containing such frames:",
          Counter(r["drive"] for r in dups).most_common())
    for r in sorted(dups, key=lambda r: r["min_mse"])[:10]:
        print(f"  {r['a_image']}  <->  {r['b_image']}  mse={r['min_mse']:.3f}")
    print("wrote", args.output)


if __name__ == "__main__":
    main()
