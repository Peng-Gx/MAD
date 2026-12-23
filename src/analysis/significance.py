"""Summarize E1 statistical repeats and run paired tests.

Scans runs_new/e1_repeats/gwcnet_<variant>_seed<seed>/*/test_result.txt.
Outputs mean/std across seeds and paired t-tests for key comparisons.
"""
import csv
import os
import re
from collections import defaultdict

import numpy as np

SUB = os.environ.get("MAD_ROOT", os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
ROOT = os.path.join(SUB, "runs_new", "e1_repeats")
OUT = os.path.join(SUB, "results", "new", "e1_repeats")


def blocks(path):
    out, cur = [], None
    for line in open(path, errors="ignore"):
        line = line.strip()
        m = re.match(r"epoch_idx:(\d+)", line)
        if m:
            if cur is not None:
                out.append(cur)
            cur = {"epoch": int(m.group(1))}
        elif cur is not None and ":" in line:
            k, v = line.split(":", 1)
            if k in ("EPE", "D1"):
                mm = re.findall(r"-?\d+\.?\d*(?:e-?\d+)?", v.split("[")[-1])
                if mm:
                    try:
                        cur[k] = float(mm[0])
                    except ValueError:
                        pass
    if cur is not None:
        out.append(cur)
    return [b for b in out if "D1" in b and "EPE" in b]


def scan():
    data = defaultdict(dict)  # variant -> seed -> {best_d1,...}
    if not os.path.isdir(ROOT):
        return data
    for name in os.listdir(ROOT):
        m = re.match(r"gwcnet_(baseline|mask|ft_only|dual)_seed(\d+)", name)
        if not m:
            continue
        variant, seed = m.group(1), int(m.group(2))
        run_root = os.path.join(ROOT, name)
        res = os.path.join(run_root, "test_result.txt")
        if not os.path.exists(res):
            cands = sorted([d for d in os.listdir(run_root) if os.path.isdir(os.path.join(run_root, d))])
            if not cands:
                continue
            res = os.path.join(run_root, cands[-1], "test_result.txt")
            if not os.path.exists(res):
                continue
        bs = blocks(res)
        if not bs:
            continue
        best = min(bs, key=lambda b: b["D1"])
        last = max(bs, key=lambda b: b["epoch"])
        data[variant][seed] = {
            "best_epoch": best["epoch"], "best_d1": best["D1"] * 100, "best_epe": best["EPE"],
            "last_epoch": last["epoch"], "last_d1": last["D1"] * 100, "last_epe": last["EPE"],
        }
    return data


def main():
    os.makedirs(OUT, exist_ok=True)
    data = scan()
    variants = ["baseline", "mask", "ft_only", "dual"]
    rows = []
    for v in variants:
        for seed, d in sorted(data.get(v, {}).items()):
            rows.append([v, seed] + [d[k] for k in ["best_epoch", "best_d1", "best_epe",
                                                    "last_epoch", "last_d1", "last_epe"]])
    with open(os.path.join(OUT, "per_seed.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["variant", "seed", "best_epoch", "best_d1", "best_epe",
                    "last_epoch", "last_d1", "last_epe"])
        w.writerows(rows)

    def vals(v, key):
        return [d[key] for d in data.get(v, {}).values()]

    summary_rows = []
    for v in variants:
        for key in ["best_d1", "best_epe", "last_d1", "last_epe"]:
            x = vals(v, key)
            if x:
                summary_rows.append([v, key, len(x), float(np.mean(x)), float(np.std(x))])
    with open(os.path.join(OUT, "summary.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["variant", "metric", "n", "mean", "std"])
        w.writerows(summary_rows)

    def paired(a, b, key):
        seeds = sorted(set(data.get(a, {})) & set(data.get(b, {})))
        if len(seeds) < 2:
            return None
        xa = np.array([data[a][s][key] for s in seeds])
        xb = np.array([data[b][s][key] for s in seeds])
        diff = xa - xb
        out = {"n": len(seeds), "mean_diff": float(np.mean(diff)), "std_diff": float(np.std(diff, ddof=1))}
        try:
            from scipy import stats
            t, p = stats.ttest_rel(xa, xb)
            out["t"] = float(t)
            out["p"] = float(p)
        except Exception:
            out["t"] = None
            out["p"] = None
        return out

    with open(os.path.join(OUT, "paired_tests.md"), "w") as f:
        f.write("# E1 paired comparisons (GwcNet)\n\n")
        f.write("Pairs use the same seeds; difference = first - second.\n\n")
        for a, b in [("mask", "baseline"), ("dual", "ft_only")]:
            f.write(f"## {a} vs {b}\n\n")
            f.write("| metric | n | mean diff | std diff | t | p |\n|---|---|---|---|---|---|\n")
            for key in ["best_d1", "best_epe", "last_d1", "last_epe"]:
                r = paired(a, b, key)
                if r:
                    f.write(f"| {key} | {r['n']} | {r['mean_diff']:.4f} | {r['std_diff']:.4f} | "
                            f"{r['t']} | {r['p']} |\n")
            f.write("\n")

    print("wrote", os.path.join(OUT, "per_seed.csv"))
    print("wrote", os.path.join(OUT, "summary.csv"))
    print("wrote", os.path.join(OUT, "paired_tests.md"))


if __name__ == "__main__":
    main()
