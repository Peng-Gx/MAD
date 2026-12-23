"""Collect training/testing results produced by the new experiment drivers.

Scans `runs_new/` (training runs) and `results/new/` (evaluation runs) for
`config.txt` + `train_result.txt` / `test_result.txt` and writes:

  results/new/collected/test_runs.csv    one row per evaluation run
  results/new/collected/train_runs.csv   one row per training run
  results/new/collected/summary.md       grouped markdown view

Both "last epoch" and "best-by-D1 epoch" numbers are reported, because the
paper's tables were produced with "best" checkpoints while several original
runs trained past their best epoch.

Usage:
  python src/analysis/collect_new_results.py
  python src/analysis/collect_new_results.py --roots paper_runs  # sanity check
"""
import argparse
import csv
import os
import re

SUB = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
STAMP = re.compile(r"^\d{4}-\d{2}-\d{2}_\d{2}-\d{2}-\d{2}$")
NUM = re.compile(r"-?\d+\.?\d*(?:[eE][-+]?\d+)?")


def parse_blocks(path):
    """Parse `epoch_idx:N` blocks with `key:value` or `key:[value]` lines."""
    blocks, cur = [], None
    if not os.path.exists(path):
        return blocks
    for line in open(path, errors="ignore"):
        line = line.strip()
        m = re.match(r"epoch_idx:(\d+)", line)
        if m:
            if cur:
                blocks.append(cur)
            cur = {"epoch": int(m.group(1))}
            continue
        if cur is None or ":" not in line:
            continue
        k, v = line.split(":", 1)
        mm = NUM.search(v)
        if mm:
            try:
                cur[k.strip()] = float(mm.group(0))
            except ValueError:
                pass
    if cur:
        blocks.append(cur)
    return blocks


def read_config(path):
    cfg = {}
    if not os.path.exists(path):
        return cfg
    for line in open(path, errors="ignore"):
        if ":" in line:
            k, v = line.split(":", 1)
            cfg[k.strip()] = v.strip()
    return cfg


def run_dirs(root):
    """Yield (experiment, stamp, dirpath) for every leaf run directory."""
    for dirpath, dirnames, filenames in os.walk(root):
        if "config.txt" not in filenames:
            continue
        dirnames[:] = []  # leaf: never descend into color_disp/ etc.
        rel = os.path.relpath(dirpath, root)
        parts = rel.split(os.sep)
        if STAMP.match(parts[-1]):
            exp, stamp = "/".join(parts[:-1]) or ".", parts[-1]
        else:
            exp, stamp = rel, ""
        yield exp, stamp, dirpath


def summarize(blocks, key):
    """Return (last-epoch block, best block by `key`) over the given metric."""
    ok = [b for b in blocks if key in b]
    if not ok:
        return None, None
    last = max(ok, key=lambda b: b["epoch"])
    best = min(ok, key=lambda b: b[key])
    return last, best


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--roots", nargs="+",
                    default=[os.path.join(SUB, "runs_new"), os.path.join(SUB, "results", "new")])
    ap.add_argument("--out", default=os.path.join(SUB, "results", "new", "collected"))
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)
    test_rows, train_rows = [], []

    for root in args.roots:
        if not os.path.isdir(root):
            continue
        for exp, stamp, d in run_dirs(root):
            cfg = read_config(os.path.join(d, "config.txt"))
            tb = parse_blocks(os.path.join(d, "test_result.txt"))
            rb = parse_blocks(os.path.join(d, "train_result.txt"))
            if not tb and not rb:
                continue
            n_epochs = int(float(cfg.get("epochs", 0) or 0))
            tr_rows = [b for b in rb if "epoch" in b and b["epoch"] >= 1]
            t_last, t_best = summarize(tb, "D1")
            common = {
                "root": os.path.basename(os.path.normpath(root)),
                "experiment": exp,
                "stamp": stamp,
                "dataset": cfg.get("dataset", ""),
                "seed": cfg.get("seed", ""),
                "epochs_cfg": n_epochs,
                "ckpt_teacher1": cfg.get("loadtchckpt", ""),
                "ckpt_teacher2": cfg.get("loadtchckpt2", ""),
                "ckpt_student": cfg.get("loadstuckpt", cfg.get("loadckpt", "")),
            }
            if tb:
                last = tb[-1]
                test_rows.append(dict(common, **{
                    "n_test_epochs": len(tb),
                    "eval_epoch_last": last.get("epoch"),
                    "D1_last": last.get("D1"),
                    "EPE_last": last.get("EPE"),
                    "Thres1_last": last.get("Thres1"),
                    "best_epoch": t_best.get("epoch") if t_best else "",
                    "D1_best": t_best.get("D1") if t_best else "",
                    "EPE_best": t_best.get("EPE") if t_best else "",
                    "D1_best_pct": round(t_best["D1"] * 100, 4) if t_best else "",
                    "D1_last_pct": round(last["D1"] * 100, 4) if last.get("D1") is not None else "",
                }))
            if tr_rows:
                last = max(tr_rows, key=lambda b: b["epoch"])
                train_rows.append(dict(common, **{
                    "epochs_done": len(tr_rows),
                    "epochs_cfg": n_epochs,
                    "finished": "yes" if n_epochs and len(tr_rows) >= n_epochs else "no",
                    "last_train_loss": last.get("loss"),
                }))

    def write_csv(rows, name, fields):
        if not rows:
            return
        with open(os.path.join(args.out, name), "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
            w.writeheader()
            w.writerows(rows)

    base = ["root", "experiment", "stamp", "dataset", "seed"]
    write_csv(test_rows, "test_runs.csv", base + [
        "n_test_epochs", "eval_epoch_last", "D1_last_pct", "EPE_last", "Thres1_last",
        "best_epoch", "D1_best_pct", "EPE_best", "ckpt_student"])
    write_csv(train_rows, "train_runs.csv", base + [
        "epochs_cfg", "epochs_done", "finished", "last_train_loss",
        "ckpt_teacher1", "ckpt_teacher2", "ckpt_student"])

    md = ["# New experiment results", ""]
    if test_rows:
        md += ["## Evaluation runs (last / best checked epoch)", "",
               "| experiment | stamp | epochs | D1 last | EPE last | best ep | D1 best |",
               "|---|---|---|---|---|---|---|"]
        for r in sorted(test_rows, key=lambda r: (r["experiment"], r["stamp"])):
            md.append("| {} | {} | {} | {} | {} | {} | {} |".format(
                r["experiment"], r["stamp"], r["n_test_epochs"],
                r["D1_last_pct"], r["EPE_last"], r["best_epoch"], r["D1_best_pct"]))
        md.append("")
    if train_rows:
        md += ["## Training runs", "",
               "| experiment | stamp | epochs done / cfg | finished | last train loss |",
               "|---|---|---|---|---|"]
        for r in sorted(train_rows, key=lambda r: (r["experiment"], r["stamp"])):
            md.append("| {} | {} | {} / {} | {} | {} |".format(
                r["experiment"], r["stamp"], r["epochs_done"], r["epochs_cfg"],
                r["finished"], r["last_train_loss"]))
        md.append("")
    if len(md) == 2:
        md.append("_No completed runs found yet._")
    with open(os.path.join(args.out, "summary.md"), "w") as f:
        f.write("\n".join(md) + "\n")

    print(f"test runs: {len(test_rows)}  train runs: {len(train_rows)}")
    print("wrote", args.out)


if __name__ == "__main__":
    main()
