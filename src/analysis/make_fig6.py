#!/usr/bin/env python3
"""Build the revised Fig. 6 (Cityscapes ablation visualization with six columns).

Columns: Left, Pre-trained, Baseline, +Non-occ mask, +Single-model, +Dual-model.
Rows: two Cityscapes validation images.
Sources:
  pretrained / baseline / mask / single: log_test_2026/Ablation/<stamp>/color_disp_est
  dual: results/new/fig6_dual_vis/<stamp>/color_disp_est
"""
import glob
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.image as mpimg

ROOT = os.environ.get("MAD_ROOT", os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
ORIG = os.environ.get("MAD_ORIG", os.path.dirname(ROOT))
ABL = os.path.join(ORIG, "log_test_2026/Ablation")
COLS = [
    ("Left", None),
    ("Pre-trained", os.path.join(ABL, "2026-04-15_19-19-41", "color_disp_est")),
    ("Baseline", os.path.join(ABL, "2026-04-15_19-21-59", "color_disp_est")),
    ("+ Non-occ mask", os.path.join(ABL, "2026-04-15_19-23-24", "color_disp_est")),
    ("+ Single-model", os.path.join(ABL, "2026-04-15_19-24-44", "color_disp_est")),
]
LEFT_DIR = os.path.join(ABL, "2026-04-15_19-24-44", "color_left")
dual_root = sorted(glob.glob(os.path.join(ROOT, "results/new/fig6_dual_vis/*/color_disp_est")))
DUAL_DIR = dual_root[-1] if dual_root else None
COLS.append(("+ Dual-model", DUAL_DIR))

images = [
    "leftImg8bit_val_frankfurt_frankfurt_000000_012868_leftImg8bit.png",
    "leftImg8bit_val_frankfurt_frankfurt_000001_003056_leftImg8bit.png",
]
out_dir = os.path.join(ROOT, "paper/figures")
os.makedirs(out_dir, exist_ok=True)
ncols, nrows = len(COLS), len(images)
fig, axes = plt.subplots(nrows, ncols, figsize=(2.15 * ncols, 1.95 * nrows))
for r, img in enumerate(images):
    for c, (title, d) in enumerate(COLS):
        ax = axes[r, c]
        if d is None:
            p = os.path.join(LEFT_DIR, img)
        else:
            p = os.path.join(d, img)
        if os.path.exists(p):
            ax.imshow(mpimg.imread(p))
        else:
            ax.text(0.5, 0.5, "missing", ha="center", va="center")
        ax.set_xticks([])
        ax.set_yticks([])
        for s in ax.spines.values():
            s.set_visible(False)
        if r == 0:
            ax.set_title(title, fontsize=9)
plt.subplots_adjust(left=0.005, right=0.995, top=0.94, bottom=0.005, wspace=0.02, hspace=0.02)
for ext in ("pdf", "png"):
    fig.savefig(os.path.join(out_dir, f"fig6_ablation.{ext}"), dpi=600, bbox_inches="tight")
print("wrote", os.path.join(out_dir, "fig6_ablation.pdf/png"))
