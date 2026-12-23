"""Per-image paired comparison of two models (paired bootstrap + sign test).

Reviewer 1, item 9 asks for a statistical test. Seed variance with 3 seeds is
weak evidence; this script uses the per-image results written by
src/eval/test_gwcnet.py (`test_result_single.txt`) to test the difference on the
same 200 KITTI images, which gives a much tighter CI for the same budget.

Usage:
  python src/analysis/image_paired_test.py \
    --a results/new/e1_eval/dual_seed42/<stamp>/test_result_single.txt --label_a dual \
    --b results/new/e1_eval/ft_only_seed42/<stamp>/test_result_single.txt --label_b ft_only \
    --output results/new/e1_eval/paired_dual_vs_ft_only.csv

Note: test_result_single.txt stores one block per *test batch*, labelled with the
first image of the batch. With --test_batch_size 1 the unit is a single image;
with batch size 4 the unit is a block of 4 images. Both give a valid paired test,
so the tables below report the number of blocks rather than of images.
"""
import argparse
import csv
import os
import re

import numpy as np

NUM = re.compile(r"-?\d+\.?\d*(?:[eE][-+]?\d+)?")


def parse_single(path):
    """Return {image: {metric: value}} from a test_result_single.txt file."""
    out, cur = {}, None
    for line in open(path, errors="ignore"):
        line = line.strip()
        if not line:
            cur = None
            continue
        if cur is None and ":" not in line:
            cur = line
            out[cur] = {}
            continue
        if cur is not None and ":" in line:
            k, v = line.split(":", 1)
            m = NUM.search(v)
            if m:
                out[cur][k.strip()] = float(m.group(0))
    return {k: v for k, v in out.items() if "D1" in v and "EPE" in v}


def paired(a, b, metric, n_boot=10000, seed=0):
    """Mean difference a-b with a paired bootstrap 95% CI and sign test."""
    xa = np.array([a[k][metric] for k in a])
    xb = np.array([b[k][metric] for k in b])
    diff = xa - xb
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(diff), size=(n_boot, len(diff)))
    boot = diff[idx].mean(axis=1)
    lo, hi = np.percentile(boot, [2.5, 97.5])
    wins = int((diff < 0).sum())
    losses = int((diff > 0).sum())
    p_sign = None
    try:
        from scipy.stats import wilcoxon
        p_sign = float(wilcoxon(xa, xb).pvalue)
    except Exception:
        pass
    return {
        "metric": metric,
        "n_blocks": len(diff),
        "mean_a": float(xa.mean()),
        "mean_b": float(xb.mean()),
        "mean_diff": float(diff.mean()),
        "ci95_low": float(lo),
        "ci95_high": float(hi),
        "wins_a": wins,
        "losses_a": losses,
        "p_wilcoxon": p_sign,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--a", required=True, help="test_result_single.txt of model A")
    ap.add_argument("--b", required=True, help="test_result_single.txt of model B")
    ap.add_argument("--label_a", default="A")
    ap.add_argument("--label_b", default="B")
    ap.add_argument("--output", required=True)
    ap.add_argument("--n_boot", type=int, default=10000)
    args = ap.parse_args()

    a_all, b_all = parse_single(args.a), parse_single(args.b)
    common = sorted(set(a_all) & set(b_all))
    if not common:
        raise SystemExit("no common blocks between the two files")
    a = {k: a_all[k] for k in common}
    b = {k: b_all[k] for k in common}

    rows = []
    for metric, scale, unit in (("D1", 100.0, "%"), ("EPE", 1.0, "px")):
        r = paired(a, b, metric, args.n_boot)
        for k in ("mean_a", "mean_b", "mean_diff", "ci95_low", "ci95_high"):
            r[k] = round(r[k] * scale, 4)
        r["unit"] = unit
        rows.append(r)

    os.makedirs(os.path.dirname(args.output), exist_ok=True)
    with open(args.output, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    md = os.path.splitext(args.output)[0] + ".md"
    with open(md, "w") as f:
        f.write(f"# Paired per-image comparison: {args.label_a} vs {args.label_b}\n\n")
        f.write(f"- A = `{args.a}`\n- B = `{args.b}`\n")
        f.write(f"- {len(common)} common evaluation blocks, paired bootstrap ({args.n_boot} resamples)\n")
        f.write("- one block = one test batch (run with --test_batch_size 1 for one image per block)\n\n")
        f.write("| metric | A | B | mean diff (A-B) | 95% CI | A better / worse | Wilcoxon p |\n")
        f.write("|---|---|---|---|---|---|---|\n")
        for r in rows:
            ci = f"[{r['ci95_low']}, {r['ci95_high']}]"
            p = "n/a" if r["p_wilcoxon"] is None else f"{r['p_wilcoxon']:.3g}"
            f.write(f"| {r['metric']} ({r['unit']}) | {r['mean_a']} | {r['mean_b']} | "
                    f"{r['mean_diff']} | {ci} | {r['wins_a']} / {r['losses_a']} | {p} |\n")
        f.write("\nNegative diff means A is better (lower error).\n")
    print(open(md).read())


if __name__ == "__main__":
    main()
