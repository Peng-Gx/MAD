"""Cityscapes boundary vs homogeneous error analysis.

Reviewer 3, minor 1: MAD lowers D1 but raises EPE on Cityscapes; the SGM-based
explanation should be tested. This script compares a baseline checkpoint and a
MAD checkpoint on boundary / homogeneous regions defined by GT disparity
gradients.

Usage:
  python src/analysis/boundary_error.py --backbone gwcnet \
    --ckpt_a $RUNS/2026-04-01_00-44-39/checkpoint_000001.ckpt --label_a baseline \
    --ckpt_b $RUNS/2026-03-31_22-42-12/checkpoint_000000.ckpt --label_b ours \
    --datapath $CITYSCAPES \
    --testlist data/filenames/cityscapes/cityscapes_test_2025-03-03.txt \
    --output results/analysis/cityscapes_boundary.csv
"""
import argparse
import csv
import os

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from datasets.cityscapes_dataset import CityscapesDataset

DEVICE = "cuda"


def build_model(backbone, maxdisp, ckpt):
    if backbone == "psmnet":
        from models.psmnet.stackhourglass import PSMNet
        model = PSMNet(maxdisp)
    elif backbone == "gwcnet":
        from models.gwcnet.gwcnet import GwcNet_G
        model = GwcNet_G(maxdisp)
    else:
        raise ValueError(backbone)
    model = nn.DataParallel(model)
    model.to(DEVICE)
    state = torch.load(ckpt, map_location="cpu")
    weights = state.get("model", state.get("state_dict", state))
    model.load_state_dict(weights)
    model.eval()
    return model


def stats(pred, gt, mask):
    sel = mask & (gt > 0)
    n = int(sel.sum().item())
    if n < 10:
        return float("nan"), float("nan"), n
    err = torch.abs(pred - gt)[sel]
    epe = err.mean().item()
    d1 = ((err > 3) & (err / gt[sel] > 0.05)).float().mean().item()
    return epe, d1, n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--backbone", choices=["psmnet", "gwcnet"], default="gwcnet")
    ap.add_argument("--ckpt_a", required=True)
    ap.add_argument("--label_a", default="baseline")
    ap.add_argument("--ckpt_b", required=True)
    ap.add_argument("--label_b", default="ours")
    ap.add_argument("--datapath", required=True)
    ap.add_argument("--testlist", required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--maxdisp", type=int, default=192)
    ap.add_argument("--num_workers", type=int, default=4)
    ap.add_argument("--device", default="auto", choices=["auto", "cuda", "cpu"])
    args = ap.parse_args()

    global DEVICE
    DEVICE = "cuda" if torch.cuda.is_available() and args.device != "cpu" else "cpu"
    if DEVICE == "cpu":
        torch.set_num_threads(int(os.environ.get("SLURM_CPUS_PER_TASK", os.cpu_count() or 8)))
    print(f"device={DEVICE}")

    model_a = build_model(args.backbone, args.maxdisp, args.ckpt_a)
    model_b = build_model(args.backbone, args.maxdisp, args.ckpt_b)
    dataset = CityscapesDataset(args.datapath, args.testlist, False)
    loader = DataLoader(dataset, 1, shuffle=False, num_workers=args.num_workers, drop_last=False)

    rows = []
    with torch.no_grad():
        for sample in loader:
            imgL = sample["left"].to(DEVICE)
            imgR = sample["right"].to(DEVICE)
            gt = sample["disparity"].to(DEVICE).unsqueeze(1)
            top_pad = int(sample["top_pad"])
            right_pad = int(sample["right_pad"])
            h = imgL.shape[2] - top_pad
            w = imgL.shape[3] - right_pad

            pred_a = model_a(imgL, imgR)[0].unsqueeze(1)[:, :, top_pad:, :w]
            pred_b = model_b(imgL, imgR)[0].unsqueeze(1)[:, :, top_pad:, :w]
            gt = gt[:, :, top_pad:, :w]

            valid = (gt > 0) & (gt < args.maxdisp)
            gx = torch.abs(gt[:, :, :, 1:] - gt[:, :, :, :-1])
            gy = torch.abs(gt[:, :, 1:, :] - gt[:, :, :-1, :])
            grad = torch.zeros_like(gt)
            grad[:, :, :, :-1] += gx
            grad[:, :, :-1, :] += gy
            vals = grad[valid]
            if vals.numel() > 100:
                hi = torch.quantile(vals, 0.90)
                lo = torch.quantile(vals, 0.50)
                boundary = valid & (grad >= hi)
                homogeneous = valid & (grad <= lo)
            else:
                boundary = torch.zeros_like(valid)
                homogeneous = torch.zeros_like(valid)

            row = {"image": sample["left_filename"][0], "valid_pixels": int(valid.sum().item())}
            for label, pred in [(args.label_a, pred_a), (args.label_b, pred_b)]:
                for region, mask in [("all", valid), ("boundary", boundary), ("homogeneous", homogeneous)]:
                    epe, d1, n = stats(pred, gt, mask)
                    row[f"{label}_{region}_epe"] = epe
                    row[f"{label}_{region}_d1"] = d1
                    row[f"{label}_{region}_n"] = n
            rows.append(row)

    os.makedirs(os.path.dirname(args.output), exist_ok=True)
    with open(args.output, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    print(f"images: {len(rows)}  output: {args.output}")
    for label in [args.label_a, args.label_b]:
        for region in ["all", "boundary", "homogeneous"]:
            epe = [r[f"{label}_{region}_epe"] for r in rows if not np.isnan(r[f"{label}_{region}_epe"])]
            d1 = [r[f"{label}_{region}_d1"] for r in rows if not np.isnan(r[f"{label}_{region}_d1"])]
            print(f"{label:10s} {region:12s} EPE {np.mean(epe):.4f}  D1 {np.mean(d1)*100:.3f}%")


if __name__ == "__main__":
    main()
