#!/usr/bin/env python3
"""D1-all vs epoch curves for the three-seed GwcNet repeats (KITTI 2015).

Panel (a): Stage I baseline vs mask; panel (b): Stage II ft_only vs dual.
Shaded bands are +-1 std across seeds 42/123/2024.
"""
import glob
import os
import re

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = os.environ.get("MAD_ROOT", os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
OUT = os.path.join(ROOT, "results/analysis/fig_epoch_curves")


def per_epoch(path):
    if not os.path.exists(path):
        return {}
    txt = open(path, errors="ignore").read()
    out = {}
    for b in txt.strip().split("\n\n"):
        ep = re.search(r"epoch_idx:(\d+)", b)
        d1 = re.search(r"D1:\[([\d.]+)\]", b)
        if ep and d1:
            out[int(ep.group(1))] = float(d1.group(1)) * 100
    return out


def curves(variant):
    per_seed = []
    for d in sorted(glob.glob(os.path.join(ROOT, "runs_new/e1_repeats", f"gwcnet_{variant}_seed*"))):
        res = os.path.join(d, "test_result.txt")
        if os.path.exists(res):
            per_seed.append(per_epoch(res))
    epochs = sorted(set().union(*[set(c) for c in per_seed])) if per_seed else []
    means, stds = [], []
    for e in epochs:
        vals = [c[e] for c in per_seed if e in c]
        means.append(float(np.mean(vals)))
        stds.append(float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0)
    return np.array(epochs), np.array(means), np.array(stds)


fig, axes = plt.subplots(1, 2, figsize=(8.2, 3.0), sharey=False)
for ax, title, specs in [
    (axes[0], "(a) Stage I: mask-guided fine-tuning", [("baseline", "Baseline"), ("mask", "Non-occ mask")]),
    (axes[1], "(b) Stage II: self-training", [("ft_only", "Single-model"), ("dual", "Dual-model")]),
]:
    for variant, label in specs:
        ep, m, s = curves(variant)
        ax.plot(ep, m, marker="o", ms=3, lw=1.4, label=label)
        ax.fill_between(ep, m - s, m + s, alpha=0.18)
    ax.set_xlabel("Epoch")
    ax.set_ylabel("D1-all (%)")
    ax.set_title(title, fontsize=9)
    ax.grid(alpha=0.25)
    ax.legend(fontsize=7, frameon=False)
    ax.tick_params(labelsize=7)
axes[0].annotate("best-epoch selection\nuses the same 200 images", xy=(0.02, 0.04),
                 xycoords="axes fraction", fontsize=6.5, color="0.35")
plt.tight_layout()
fig.savefig(OUT + ".pdf", bbox_inches="tight")
fig.savefig(OUT + ".png", dpi=300, bbox_inches="tight")
print("wrote", OUT + ".pdf/png")
