"""Aggregate precision/recall/coverage of non-occlusion masks.

Reviewer 3, major 2: Table 1 reports only 4 PSMNet images; this script reports
aggregate metrics on a defined evaluation subset, for both SceneFlow in-domain
and KITTI 2015 target-domain (left+right GT).

Usage:
  python src/analysis/mask_aggregate.py --backbone psmnet --dataset sceneflow_dual \
    --datapath $SCENEFLOW --testlist data/filenames/sceneflow/sub_sceneflow_dual_test_sub10.txt \
    --loadckpt $PRETRAINED/psmnet_pretrained_sceneflow_new.tar --output results/analysis/mask_sceneflow.csv

  python src/analysis/mask_aggregate.py --backbone psmnet --dataset kitti_dual \
    --datapath $SCENEFLOW/kitti15 --testlist data/filenames/kitti1215/kitti15_train_all_dual.txt \
    --loadckpt $PRETRAINED/psmnet_pretrained_sceneflow_new.tar --output results/analysis/mask_kitti.csv
"""
import argparse
import csv
import os

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

from datasets.sceneflow_dual_dataset import SceneFlowDualDataset
from datasets.kitti_dual_dataset import KITTIDualDataset

DEVICE = "cuda"


def warp(x, disp):
    """Warp x (right view) to the left view; same convention as training code."""
    B, C, H, W = x.size()
    xx = torch.arange(0, W).view(1, -1).repeat(H, 1)
    yy = torch.arange(0, H).view(-1, 1).repeat(1, W)
    xx = xx.view(1, 1, H, W).repeat(B, 1, 1, 1)
    yy = yy.view(1, 1, H, W).repeat(B, 1, 1, 1)
    grid = torch.cat((xx, yy), 1).float()
    if x.is_cuda:
        grid = grid.cuda()
    vgrid = grid
    vgrid[:, :1, :, :] = vgrid[:, :1, :, :] - disp
    vgrid[:, 0, :, :] = 2.0 * vgrid[:, 0, :, :] / max(W - 1, 1) - 1.0
    vgrid[:, 1, :, :] = 2.0 * vgrid[:, 1, :, :] / max(H - 1, 1) - 1.0
    vgrid = vgrid.permute(0, 2, 3, 1)
    return F.grid_sample(x, vgrid, align_corners=True)


def build_model(backbone, maxdisp):
    if backbone == "psmnet":
        from models.psmnet.stackhourglass import PSMNet
        return PSMNet(maxdisp)
    if backbone == "gwcnet":
        from models.gwcnet.gwcnet import GwcNet_G
        return GwcNet_G(maxdisp)
    raise ValueError(backbone)


def load_model(backbone, maxdisp, ckpt):
    model = build_model(backbone, maxdisp)
    model = nn.DataParallel(model)
    model.to(DEVICE)
    state = torch.load(ckpt, map_location="cpu")
    weights = state.get("model", state.get("state_dict", state))
    model.load_state_dict(weights)
    model.eval()
    return model


def metrics(pred, gt, valid):
    pred = pred & valid
    gt = gt & valid
    tp = (pred & gt).float().sum().item()
    fp = (pred & ~gt).float().sum().item()
    fn = (~pred & gt).float().sum().item()
    precision = tp / (tp + fp + 1e-8)
    recall = tp / (tp + fn + 1e-8)
    f1 = 2 * precision * recall / (precision + recall + 1e-8)
    coverage = pred.float().sum().item() / (valid.float().sum().item() + 1e-8)
    iou = tp / (tp + fp + fn + 1e-8)
    return precision, recall, f1, coverage, iou


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--backbone", choices=["psmnet", "gwcnet"], required=True)
    ap.add_argument("--dataset", choices=["sceneflow_dual", "kitti_dual"], required=True)
    ap.add_argument("--datapath", required=True)
    ap.add_argument("--testlist", required=True)
    ap.add_argument("--loadckpt", required=True)
    ap.add_argument("--maxdisp", type=int, default=192)
    ap.add_argument("--batch_size", type=int, default=1)
    ap.add_argument("--num_workers", type=int, default=4)
    ap.add_argument("--output", required=True)
    ap.add_argument("--device", default="auto", choices=["auto", "cuda", "cpu"],
                    help="auto: cuda if available (GPU jobs) else cpu (cpuXeon partition)")
    args = ap.parse_args()

    global DEVICE
    DEVICE = "cuda" if torch.cuda.is_available() and args.device != "cpu" else "cpu"
    if DEVICE == "cpu":
        torch.set_num_threads(int(os.environ.get("SLURM_CPUS_PER_TASK", os.cpu_count() or 8)))
    print(f"device={DEVICE}")

    if args.dataset == "sceneflow_dual":
        dataset = SceneFlowDualDataset(args.datapath, args.testlist, False)
        key_left, key_right = "disparity_left", "disparity_right"
    else:
        dataset = KITTIDualDataset(args.datapath, args.testlist, False)
        key_left, key_right = "disparity", "disparity_right"
    loader = DataLoader(dataset, args.batch_size, shuffle=False,
                        num_workers=args.num_workers, drop_last=False)

    model = load_model(args.backbone, args.maxdisp, args.loadckpt)
    thresholds = [("1px", 1.0), ("2px", 2.0), ("3px", 3.0), ("1pct", None)]
    rows = []
    with torch.no_grad():
        for sample in loader:
            imgL = sample["left"].to(DEVICE)
            imgR = sample["right"].to(DEVICE)
            gtL = sample[key_left].to(DEVICE).unsqueeze(1)
            gtR = sample[key_right].to(DEVICE).unsqueeze(1)

            dispL = model(imgL, imgR)[0].unsqueeze(1)
            dispR = model(imgR.flip(3), imgL.flip(3))[0].unsqueeze(1).flip(3)
            dispR2L = warp(dispR, dispL)

            gtR2L = warp(gtR, gtL)
            valid = (gtL > 0) & (gtR2L > 0)
            gt_mask = (torch.abs(gtR2L - gtL) < 0.01 * gtL) & valid

            row = {"image": sample["left_filename"][0],
                   "valid_ratio": valid.float().mean().item(),
                   "gt_noc_ratio": gt_mask.float().sum().item() / (valid.float().sum().item() + 1e-8)}
            for name, th in thresholds:
                if th is None:
                    pred_mask = (torch.abs(dispR2L - dispL) < 0.01 * dispL)
                else:
                    pred_mask = (torch.abs(dispR2L - dispL) < th)
                p, r, f1, cov, iou = metrics(pred_mask, gt_mask, valid)
                row[f"{name}_precision"] = p
                row[f"{name}_recall"] = r
                row[f"{name}_f1"] = f1
                row[f"{name}_coverage"] = cov
                row[f"{name}_iou"] = iou
            rows.append(row)

    os.makedirs(os.path.dirname(args.output), exist_ok=True)
    keys = list(rows[0].keys())
    with open(args.output, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)

    print(f"images: {len(rows)}  output: {args.output}")
    print(f"{'threshold':8s} {'precision':>20s} {'recall':>20s} {'f1':>20s} {'coverage':>20s} {'iou':>20s}")
    for name, _ in thresholds:
        def ms(key):
            vals = [r[f"{name}_{key}"] for r in rows]
            return f"{np.mean(vals):.4f}±{np.std(vals):.4f}"
        print(f"{name:8s} {ms('precision'):>20s} {ms('recall'):>20s} {ms('f1'):>20s} {ms('coverage'):>20s} {ms('iou'):>20s}")
    gt_ratio = [r["gt_noc_ratio"] for r in rows]
    print(f"all-valid reference (GT non-occluded ratio): {np.mean(gt_ratio):.4f}±{np.std(gt_ratio):.4f}")


if __name__ == "__main__":
    main()
