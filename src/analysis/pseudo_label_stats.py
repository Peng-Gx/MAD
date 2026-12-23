"""Pseudo-label coverage / error analysis for source-only, ft-only and dual.

Reviewer 3, major 1:
  - report coverage and error separately for pixels accepted only from the
    source model, only from the fine-tuned model, and from both;
  - compare at matched effective label counts;
  - measure boundary vs homogeneous errors.

This script loads both teachers, applies the same multi-level consistency
filter as Stage II, and reports per-image and aggregate statistics. It does not
train anything.

Usage (KITTI 2015):
  python src/analysis/pseudo_label_stats.py --backbone gwcnet \
    --source_ckpt $PRETRAINED/gwcnet_g_sf_checkpoint_000015.ckpt \
    --ft_ckpt $RUNS/2026-03-22_14-34-37/checkpoint_000002.ckpt \
    --datapath $SCENEFLOW/kitti15 \
    --testlist data/filenames/kitti1215/kitti15_train_all.txt \
    --output_dir results/analysis/pseudo_labels_gwcnet
"""
import argparse
import csv
import os

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

from datasets.kitti_dataset_1215 import KITTIDataset

DEVICE = "cuda"


def warp(x, disp):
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


def SSIM(x, y):
    C1 = 0.01 ** 2
    C2 = 0.03 ** 2
    mu_x = F.avg_pool2d(x, 3, 1, 1)
    mu_y = F.avg_pool2d(y, 3, 1, 1)
    sigma_x = F.avg_pool2d(x ** 2, 3, 1, 1) - mu_x ** 2
    sigma_y = F.avg_pool2d(y ** 2, 3, 1, 1) - mu_y ** 2
    sigma_xy = F.avg_pool2d(x * y, 3, 1, 1) - mu_x * mu_y
    SSIM_n = (2 * mu_x * mu_y + C1) * (2 * sigma_xy + C2)
    SSIM_d = (mu_x ** 2 + mu_y ** 2 + C1) * (sigma_x + sigma_y + C2)
    return torch.clamp((1 - SSIM_n / SSIM_d) / 2, 0, 1)


def get_left_pseudo(model, imgL, imgR):
    """Return left disparity and the multi-level verified mask."""
    pl = model(imgL, imgR)[0].unsqueeze(1)
    pr = model(imgR.flip(3), imgL.flip(3))[0].unsqueeze(1).flip(3)
    pr2l = warp(pr, pl)
    pl2r = warp(pl.flip(3), pr.flip(3)).flip(3)
    pr22l = warp(pl2r, pl)
    pl22r = warp(pr2l.flip(3), pr.flip(3)).flip(3)

    mask = (torch.abs(pr2l - pl) < pl * 0.01) & (torch.abs(pr22l - pl) < pl * 0.01) \
        & (torch.abs(pr22l - pr2l) < pl * 0.01) & (torch.abs(pr2l - pl) < 1) \
        & (torch.abs(pr22l - pl) < 1) & (torch.abs(pr22l - pr2l) < 1)

    img_r2l = warp(imgR, pl)
    img_l2r = warp(imgL.flip(3), pr.flip(3)).flip(3)
    img_l2r2l = warp(img_l2r, pl)
    # channel average, as in the Stage II filter (`torch.sum(...,dim=1)/3`)
    rec_l = torch.sum(0.85 * SSIM(img_r2l, imgL) + 0.15 * torch.abs(img_r2l - imgL),
                      dim=1, keepdim=True) / 3
    rec_ll = torch.sum(0.85 * SSIM(img_l2r2l, imgL) + 0.15 * torch.abs(img_l2r2l - imgL),
                       dim=1, keepdim=True) / 3
    mask = mask & (rec_l < 0.5) & (rec_ll < 0.5)
    return pl, mask, imgL, imgR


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


def error_stats(pred, gt, mask):
    sel = mask & (gt > 0)
    n = sel.float().sum().item()
    if n < 10:
        return float("nan"), float("nan"), int(n)
    err = torch.abs(pred - gt)[sel]
    epe = err.mean().item()
    d1 = ((err > 3) & (err / gt[sel] > 0.05)).float().mean().item()
    return epe, d1, int(n)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--backbone", choices=["psmnet", "gwcnet"], required=True)
    ap.add_argument("--source_ckpt", required=True)
    ap.add_argument("--ft_ckpt", required=True)
    ap.add_argument("--datapath", required=True)
    ap.add_argument("--testlist", required=True)
    ap.add_argument("--output_dir", required=True)
    ap.add_argument("--maxdisp", type=int, default=192)
    ap.add_argument("--batch_size", type=int, default=1)
    ap.add_argument("--num_workers", type=int, default=4)
    ap.add_argument("--device", default="auto", choices=["auto", "cuda", "cpu"])
    args = ap.parse_args()

    global DEVICE
    DEVICE = "cuda" if torch.cuda.is_available() and args.device != "cpu" else "cpu"
    if DEVICE == "cpu":
        torch.set_num_threads(int(os.environ.get("SLURM_CPUS_PER_TASK", os.cpu_count() or 8)))
    print(f"device={DEVICE}")

    dataset = KITTIDataset(args.datapath, args.datapath, args.testlist, False)
    loader = DataLoader(dataset, args.batch_size, shuffle=False,
                        num_workers=args.num_workers, drop_last=False)
    source = build_model(args.backbone, args.maxdisp, args.source_ckpt)
    ft = build_model(args.backbone, args.maxdisp, args.ft_ckpt)

    rows = []
    with torch.no_grad():
        for sample in loader:
            imgL = sample["left"].to(DEVICE)
            imgR = sample["right"].to(DEVICE)
            gt = sample["disparity"].to(DEVICE).unsqueeze(1)
            top_pad = sample["top_pad"].item() if torch.is_tensor(sample["top_pad"]) else sample["top_pad"]
            right_pad = sample["right_pad"].item() if torch.is_tensor(sample["right_pad"]) else sample["right_pad"]

            pred_pre, mask_pre, _, _ = get_left_pseudo(source, imgL, imgR)
            pred_ft, mask_ft, _, _ = get_left_pseudo(ft, imgL, imgR)

            # crop padding after prediction; the network needs the padded size
            if top_pad or right_pad:
                h = imgL.shape[2] - top_pad
                w = imgL.shape[3] - right_pad
                pred_pre = pred_pre[:, :, top_pad:, :w]
                pred_ft = pred_ft[:, :, top_pad:, :w]
                mask_pre = mask_pre[:, :, top_pad:, :w]
                mask_ft = mask_ft[:, :, top_pad:, :w]
                imgL = imgL[:, :, top_pad:, :w]
                gt = gt[:, :, top_pad:, :w]

            valid = (gt > 0) & (gt < args.maxdisp)
            union = mask_pre | mask_ft
            both = mask_pre & mask_ft
            pre_only = mask_pre & ~mask_ft
            ft_only = mask_ft & ~mask_pre

            # Stage II fusion: max where both pass; otherwise use the only verified model
            fused = pred_ft.clone()
            fused[pre_only] = pred_pre[pre_only]
            if both.any():
                fused[both] = torch.max(pred_pre[both], pred_ft[both])

            # image-gradient region split over valid GT pixels
            gray = imgL.mean(dim=1, keepdim=True)
            gx = torch.abs(gray[:, :, :, 1:] - gray[:, :, :, :-1])
            gy = torch.abs(gray[:, :, 1:, :] - gray[:, :, :-1, :])
            grad = torch.zeros_like(gray)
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

            row = {"image": sample["left_filename"][0],
                   "valid_pixels": int(valid.sum().item()),
                   "coverage_pre": mask_pre[valid].float().mean().item(),
                   "coverage_ft": mask_ft[valid].float().mean().item(),
                   "coverage_union": union[valid].float().mean().item(),
                   "coverage_both": both[valid].float().mean().item(),
                   "coverage_pre_only": pre_only[valid].float().mean().item(),
                   "coverage_ft_only": ft_only[valid].float().mean().item()}

            for name, m, pred in [("pre_only", pre_only, pred_pre),
                                  ("ft_only", ft_only, pred_ft),
                                  ("both", both, fused),
                                  ("union", union, fused)]:
                epe, d1, n = error_stats(pred, gt, m)
                row[f"{name}_n"] = n
                row[f"{name}_epe"] = epe
                row[f"{name}_d1"] = d1

            for name, model_pred in [("pre", pred_pre), ("ft", pred_ft)]:
                row[f"{name}_epe_all"] = error_stats(model_pred, gt, valid)[0]
                row[f"{name}_d1_all"] = error_stats(model_pred, gt, valid)[1]
                row[f"{name}_epe_boundary"] = error_stats(model_pred, gt, boundary)[0]
                row[f"{name}_d1_boundary"] = error_stats(model_pred, gt, boundary)[1]
                row[f"{name}_epe_homogeneous"] = error_stats(model_pred, gt, homogeneous)[0]
                row[f"{name}_d1_homogeneous"] = error_stats(model_pred, gt, homogeneous)[1]

            # matched-count comparison: subsample the larger subsets to the smallest count
            counts = {k: int(row[f"{k}_n"]) for k in ("pre_only", "ft_only", "both")}
            min_n = min(v for v in counts.values() if v > 0) if any(v > 0 for v in counts.values()) else 0
            if min_n > 0:
                g = torch.Generator(device=gt.device).manual_seed(0)
                for k, m in [("pre_only", pre_only), ("ft_only", ft_only), ("both", both)]:
                    idx = m.nonzero()
                    if idx.shape[0] > min_n:
                        sel = torch.randperm(idx.shape[0], generator=g, device=gt.device)[:min_n]
                        idx = idx[sel]
                    mm = torch.zeros_like(m)
                    mm[idx[:, 0], idx[:, 1], idx[:, 2], idx[:, 3]] = True
                    pred = {"pre_only": pred_pre, "ft_only": pred_ft, "both": fused}[k]
                    row[f"{k}_matched_epe"] = error_stats(pred, gt, mm)[0]
                    row[f"{k}_matched_d1"] = error_stats(pred, gt, mm)[1]
            rows.append(row)

    os.makedirs(args.output_dir, exist_ok=True)
    per_image = os.path.join(args.output_dir, "per_image.csv")
    keys = list(rows[0].keys())
    with open(per_image, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)

    # aggregate over images (NaN ignored). Median/IQR are reported alongside the
    # mean because a single image where the max-fusion picks a large outlier
    # disparity can dominate the mean EPE.
    summary = {}
    for k in keys:
        if k == "image":
            continue
        vals = [r[k] for r in rows if isinstance(r[k], (int, float)) and not np.isnan(r[k])]
        if vals:
            q25, med, q75 = np.percentile(vals, [25, 50, 75])
            summary[k] = (float(np.mean(vals)), float(np.std(vals)), len(vals),
                          float(med), float(q25), float(q75))
    with open(os.path.join(args.output_dir, "summary.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["metric", "mean", "std", "n_images", "median", "q25", "q75"])
        for k, (m, s, n, med, q25, q75) in summary.items():
            w.writerow([k, f"{m:.6f}", f"{s:.6f}", n, f"{med:.6f}", f"{q25:.6f}", f"{q75:.6f}"])

    print(f"images: {len(rows)}  output: {args.output_dir}")
    for k in ["coverage_pre", "coverage_ft", "coverage_union", "coverage_both",
              "coverage_pre_only", "coverage_ft_only",
              "pre_only_epe", "ft_only_epe", "both_epe",
              "pre_epe_boundary", "ft_epe_boundary",
              "pre_epe_homogeneous", "ft_epe_homogeneous"]:
        if k in summary:
            print(f"{k:24s} mean {summary[k][0]:.4f} ± {summary[k][1]:.4f}   "
                  f"median {summary[k][3]:.4f}")


if __name__ == "__main__":
    main()
