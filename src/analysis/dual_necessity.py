"""Where does dual-model self-training actually help?

Reviewer 3, major 1 asks whether the dual-model gain is real. The paired test on
GwcNet (results/new/e1_pair) shows dual wins on 124/200 KITTI images but the mean
gain is only 0.012 points. This script asks a sharper question: is the gain
concentrated where the source model is reliable?

Inputs (all already produced):
  - per-image D1/EPE of single and dual  : results/new/e1_pair/*/*/test_result_single.txt
  - per-image source-model error         : results/analysis/pseudo_labels_<bb>/per_image.csv
  - Table 6 numbers for cross-backbone   : copied below with the paper reference

Output: results/analysis/dual_necessity.md
"""
import csv
import os
import re
from collections import defaultdict

import numpy as np

SUB = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
NUM = re.compile(r"-?\d+\.?\d*(?:[eE][-+]?\d+)?")

# Table 6 of paper/main.tex (lines 627-631): target-domain D1-all on KITTI 2015.
# Columns: pre-trained, +Single-model, +Dual-model.
TABLE6 = {
    "PSMNet": (28.20, 4.52, 4.46),
    "GwcNet": (12.83, 3.94, 3.93),
    "ACVNet": (11.44, 3.66, 3.59),
    "CoEx": (14.57, 4.38, 4.24),
    "CFNet": (5.76, 4.01, 3.88),
}


def parse_single(path):
    """{image: {D1, EPE}} from test_result_single.txt (one block per image)."""
    out, cur = {}, None
    for line in open(path, errors="ignore"):
        line = line.strip()
        if not line:
            cur = None
            continue
        if cur is None and ":" not in line:
            cur = line.split("/")[-1]
            out[cur] = {}
            continue
        if cur and ":" in line:
            k, v = line.split(":", 1)
            m = NUM.search(v.split("[")[-1])
            if m:
                out[cur][k.strip()] = float(m.group(0))
    return {k: v for k, v in out.items() if "D1" in v and "EPE" in v}


def latest(pattern_dir):
    dirs = sorted(d for d in os.listdir(pattern_dir)
                  if re.match(r"^\d{4}-\d{2}-\d{2}_\d{2}-\d{2}-\d{2}$", d))
    return os.path.join(pattern_dir, dirs[-1]) if dirs else None


def main():
    lines = ["# Is the dual model necessary? (GwcNet, KITTI 2015, 200 images)", ""]

    dual_dir = latest(os.path.join(SUB, "results/new/e1_pair/gwcnet_dual_ep8"))
    single_dir = latest(os.path.join(SUB, "results/new/e1_pair/gwcnet_single_ep9"))
    dual = parse_single(os.path.join(dual_dir, "test_result_single.txt"))
    single = parse_single(os.path.join(single_dir, "test_result_single.txt"))
    pre = {}
    pp = os.path.join(SUB, "results/analysis/pseudo_labels_gwcnet/per_image.csv")
    for r in csv.DictReader(open(pp)):
        pre[os.path.basename(r["image"])] = float(r["pre_epe_all"])

    common = sorted(set(dual) & set(single) & set(pre))
    d1d = np.array([dual[k]["D1"] * 100 for k in common])
    d1s = np.array([single[k]["D1"] * 100 for k in common])
    diff = d1d - d1s
    pre_err = np.array([pre[k] for k in common])

    lines += ["## 1. Overall", "",
              f"- images: {len(common)}",
              f"- dual better on {int((diff < 0).sum())} / {len(diff)} images",
              f"- mean ΔD1 (dual − single): {diff.mean():+.3f} points, median {np.median(diff):+.3f}",
              f"- worst regression {diff.max():+.2f}, best gain {diff.min():+.2f}",
              ""]

    # tail behaviour: does dual help the hard images?
    order = np.argsort(-d1s)
    n = len(order)
    lines += ["## 2. Gain vs image difficulty (sorted by single-model D1)", "",
              "| group | n | mean single D1 | mean dual D1 | mean ΔD1 |",
              "|---|---|---|---|---|"]
    for name, sel in (("hardest 10%", order[: n // 10]),
                      ("hardest 25%", order[: n // 4]),
                      ("middle", order[n // 4: 3 * n // 4]),
                      ("easiest 25%", order[3 * n // 4:])):
        lines.append(f"| {name} | {len(sel)} | {d1s[sel].mean():.2f} | {d1d[sel].mean():.2f} | "
                     f"{diff[sel].mean():+.3f} |")
    lines.append("")

    # does the gain depend on source-model reliability?
    q = np.quantile(pre_err, [0.25, 0.5, 0.75])
    groups = {"pre error Q1 (best source)": pre_err <= q[0],
              "Q2": (pre_err > q[0]) & (pre_err <= q[1]),
              "Q3": (pre_err > q[1]) & (pre_err <= q[2]),
              "Q4 (worst source)": pre_err > q[2]}
    lines += ["## 3. Gain vs source-model reliability on the same image", "",
              "Quartiles of the pre-trained model's per-image EPE (`pre_epe_all`).", "",
              "| group | n | pre EPE | mean ΔD1 | dual better |",
              "|---|---|---|---|---|"]
    for name, sel in groups.items():
        lines.append(f"| {name} | {int(sel.sum())} | {pre_err[sel].mean():.2f} | "
                     f"{diff[sel].mean():+.3f} | {int((diff[sel] < 0).sum())}/{int(sel.sum())} |")
    lines.append("")

    # cross-backbone: dual gain vs source-model quality (paper Table 6)
    xs = np.array([v[0] for v in TABLE6.values()])
    gains = np.array([v[1] - v[2] for v in TABLE6.values()])
    lines += ["## 4. Cross-backbone (paper Table 6)", "",
              "| backbone | pre-trained D1 | +single | +dual | dual gain |", "|---|---|---|---|---|"]
    for bb, (p, s, d) in TABLE6.items():
        lines.append(f"| {bb} | {p:.2f} | {s:.2f} | {d:.2f} | {s-d:+.2f} |")
    rho = None
    try:
        from scipy.stats import spearmanr
        rho = spearmanr(xs, gains).correlation
    except Exception:
        pass
    lines += ["", f"Spearman correlation between pre-trained D1 and dual gain: "
              f"{'n/a' if rho is None else f'{rho:+.2f}'} (n=5).", ""]

    out = os.path.join(SUB, "results/analysis/dual_necessity.md")
    with open(out, "w") as f:
        f.write("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
