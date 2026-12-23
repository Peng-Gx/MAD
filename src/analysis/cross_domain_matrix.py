"""Same-path 3x3 cross-domain comparison: Baseline vs MAD (GwcNet).

Reviewer 3, major 4: Table 5 compared MAD(K)->DS with baseline(D)->DS, which are
different adaptation paths. This script puts both methods on the same grid:
each model is adapted on one source domain and tested on all three domains.

Baseline cells come from the CPU re-runs in results/new/e7_cross_domain/
(pending cells are left empty until the GPU job finishes them). MAD cells come
from the paper runs; the checkpoint used by every MAD test is printed next to
the numbers for auditability.

Output: results/new/e7_cross_domain/same_path_matrix.{csv,md}
"""
import csv
import os
import re

SUB = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
NUM = re.compile(r"-?\d+\.?\d*(?:[eE][-+]?\d+)?")

SOURCES = ["kitti_raw", "cityscapes", "drivingstereo"]
TARGETS = ["kitti", "cityscapes", "drivingstereo"]

# MAD test runs (paper). Key: (source, target).
#   kitti_raw -> kitti_raw is the training run itself (its own per-epoch test on
#   KITTI 2015), because no separate K->K test was run for this checkpoint.
MAD_RUNS = {
    ("kitti_raw", "kitti"): "paper_runs/table5_crossdomain/2026-04-03_18-09-03",
    ("kitti_raw", "cityscapes"): "paper_runs/table5_crossdomain/2026-04-15_02-10-17",
    ("kitti_raw", "drivingstereo"): "paper_runs/table5_crossdomain/2026-04-15_02-05-20",
    ("cityscapes", "kitti"): "paper_runs/table5_crossdomain/2026-04-15_02-22-40",
    ("cityscapes", "cityscapes"): "paper_runs/table3_generalization/2026-04-14_17-07-32",
    ("cityscapes", "drivingstereo"): "paper_runs/table5_crossdomain/2026-04-15_02-08-10",
    ("drivingstereo", "kitti"): "paper_runs/table5_crossdomain/2026-04-15_02-25-46",
    ("drivingstereo", "cityscapes"): "paper_runs/table5_crossdomain/2026-04-15_02-27-23",
    ("drivingstereo", "drivingstereo"): "paper_runs/table3_generalization/2026-04-14_20-25-28",
}

BASE_ROOT = os.path.join(SUB, "results", "new", "e7_cross_domain")
OUT_DIR = BASE_ROOT
BASE_DIRS = {
    (s, t): os.path.join(BASE_ROOT, f"from_{s.replace('_raw', '')}", f"to_{t.replace('_raw', '')}")
    for s in SOURCES for t in TARGETS
}


def last_block(path):
    """Return the metrics of the last `epoch_idx` block, or None."""
    if not os.path.exists(path):
        return None
    cur, last = None, None
    for line in open(path, errors="ignore"):
        line = line.strip()
        if line.startswith("epoch_idx:"):
            if cur:
                last = cur
            cur = {}
        elif cur is not None and ":" in line:
            k, v = line.split(":", 1)
            m = NUM.search(v)
            if m:
                cur[k.strip()] = float(m.group(0))
    if cur:
        last = cur
    if last and "D1" in last and "EPE" in last:
        return last
    return None


def latest_stamp(dirpath):
    if not os.path.isdir(dirpath):
        return None
    stamps = sorted(d for d in os.listdir(dirpath)
                    if re.match(r"^\d{4}-\d{2}-\d{2}_\d{2}-\d{2}-\d{2}$", d))
    return os.path.join(dirpath, stamps[-1]) if stamps else None


def ckpt_of(run_dir):
    cfg = os.path.join(run_dir, "config.txt")
    if not os.path.exists(cfg):
        return ""
    for line in open(cfg, errors="ignore"):
        if line.startswith("loadckpt:"):
            return line.split(":", 1)[1].strip()
        if line.startswith("loadckpt "):
            return line.split(":", 1)[1].strip()
    return ""


def main():
    rows = []
    for s in SOURCES:
        for t in TARGETS:
            bdir = BASE_DIRS[(s, t)]
            stamp = latest_stamp(bdir)
            b = last_block(os.path.join(stamp, "test_result.txt")) if stamp else None
            mdir = os.path.join(SUB, MAD_RUNS[(s, t)])
            m = last_block(os.path.join(mdir, "test_result.txt"))
            row = {
                "source": s,
                "target": t,
                "baseline_D1": round(b["D1"] * 100, 3) if b else "",
                "baseline_EPE": round(b["EPE"], 3) if b else "",
                "mad_D1": round(m["D1"] * 100, 3) if m else "",
                "mad_EPE": round(m["EPE"], 3) if m else "",
                "mad_run": MAD_RUNS[(s, t)],
                "mad_ckpt": ckpt_of(mdir),
                "baseline_run": os.path.relpath(stamp, SUB) if stamp else "",
                "delta_D1": "",
            }
            if b and m:
                row["delta_D1"] = round(row["mad_D1"] - row["baseline_D1"], 3)
            rows.append(row)

    os.makedirs(OUT_DIR, exist_ok=True)
    with open(os.path.join(OUT_DIR, "same_path_matrix.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    def cell(key, s, t):
        r = next(r for r in rows if r["source"] == s and r["target"] == t)
        return "—" if r[key] == "" else str(r[key])

    md = ["# Same-path cross-domain comparison (GwcNet, D1-all % / EPE px)", "",
          "Each model is adapted on the row domain and tested on the column domain.",
          "Baseline = Stage I with an all-ones non-occlusion mask (no mask guidance);",
          "MAD = full two-stage model used in the paper's Tables 3/5 (single-model Stage II).",
          ""]
    for key, title in (("baseline", "Baseline"), ("mad", "MAD")):
        md += [f"## {title}", "",
               "| adapt \\ test | KITTI 2015 | Cityscapes | DrivingStereo |",
               "|---|---|---|---|"]
        for s in SOURCES:
            cells = " | ".join(
                f"{cell(key + '_D1', s, t)} / {cell(key + '_EPE', s, t)}" for t in TARGETS)
            md.append(f"| {s} | {cells} |")
        md.append("")

    md += ["## Delta D1 (MAD − Baseline, negative is better)", "",
           "| adapt \\ test | KITTI 2015 | Cityscapes | DrivingStereo |", "|---|---|---|---|"]
    for s in SOURCES:
        md.append("| {} | {} |".format(s, " | ".join(cell("delta_D1", s, t) for t in TARGETS)))
    md += ["", "_Empty cells are the baseline tests still queued on gpuA800._", ""]

    # Paired per-image tests on the KITTI column (written by image_paired_test.py)
    paired = []
    for s in SOURCES:
        p = os.path.join(OUT_DIR, f"paired_{s}.csv")
        if not os.path.exists(p):
            continue
        for r in csv.DictReader(open(p)):
            if r["metric"] == "D1":
                paired.append((s, r))
    if paired:
        md += ["## Paired per-image test on KITTI 2015 (MAD vs Baseline)", "",
               "| adapt | baseline D1 | MAD D1 | ΔD1 (base − MAD) | 95% CI | MAD better | Wilcoxon p |",
               "|---|---|---|---|---|---|---|"]
        for s, r in paired:
            md.append("| {} | {} | {} | {} | [{}, {}] | {} / {} images | {:.2g} |".format(
                s, r["mean_a"], r["mean_b"], r["mean_diff"], r["ci95_low"], r["ci95_high"],
                r["losses_a"], r["n_blocks"], float(r["p_wilcoxon"])))
        md.append("")

    with open(os.path.join(OUT_DIR, "same_path_matrix.md"), "w") as f:
        f.write("\n".join(md))
    print("wrote", os.path.join(OUT_DIR, "same_path_matrix.md"))
    for r in rows:
        print(f"{r['source']:>13} -> {r['target']:<13} base {r['baseline_D1']} / {r['baseline_EPE']}"
              f"   mad {r['mad_D1']} / {r['mad_EPE']}")


if __name__ == "__main__":
    main()
