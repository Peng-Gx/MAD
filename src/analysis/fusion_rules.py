"""Compare fusion rules at the pseudo-label level, including a confidence rule.

Before spending GPU time on a new Stage II variant, check whether the rule can be
expected to beat ft-only. Rules compared on the union mask (KITTI 2015, 200 imgs):

  max / min / mean : the three rules already implemented (max is the paper's)
  oracle           : per-pixel best of the two teachers (upper bound)
  conf             : agreement average + photometric-residual selection
                     (exactly the rule in src/stage2/<bb>/dual_conf.py)

Usage:
  python src/analysis/fusion_rules.py --backbone gwcnet \
    --source_ckpt $PRETRAINED/gwcnet_g_sf_checkpoint_000015.ckpt \
    --ft_ckpt $RUNS/2026-03-22_14-34-37/checkpoint_000002.ckpt \
    --datapath $SCENEFLOW/kitti15 --testlist data/filenames/kitti1215/kitti15_train_all.txt \
    --output results/analysis/fusion_rules_gwcnet.csv --device cpu --agree_tau 1.0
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
    C1, C2 = 0.01 ** 2, 0.03 ** 2
    mu_x = F.avg_pool2d(x, 3, 1, 1)
    mu_y = F.avg_pool2d(y, 3, 1, 1)
    sigma_x = F.avg_pool2d(x ** 2, 3, 1, 1) - mu_x ** 2
    sigma_y = F.avg_pool2d(y ** 2, 3, 1, 1) - mu_y ** 2
    sigma_xy = F.avg_pool2d(x * y, 3, 1, 1) - mu_x * mu_y
    n = (2 * mu_x * mu_y + C1) * (2 * sigma_xy + C2)
    d = (mu_x ** 2 + mu_y ** 2 + C1) * (sigma_x + sigma_y + C2)
    return torch.clamp((1 - n / d) / 2, 0, 1)


def getmask(teacher, imgL, imgR):
    """Return disparity, mask, left photometric residual (as dual.py)."""
    pl = teacher(imgL, imgR)[0].unsqueeze(1)
    pr = teacher(imgR.flip(3), imgL.flip(3))[0].unsqueeze(1).flip(3)
    pr2l = warp(pr, pl)
    pl2r = warp(pl.flip(3), pr.flip(3)).flip(3)
    pr22l = warp(pl2r, pl)
    mask = ((torch.abs(pr2l - pl) < pl * 0.01) & (torch.abs(pr22l - pl) < pl * 0.01)
            & (torch.abs(pr22l - pr2l) < pl * 0.01) & (torch.abs(pr2l - pl) < 1)
            & (torch.abs(pr22l - pl) < 1) & (torch.abs(pr22l - pr2l) < 1))
    img_r2l = warp(imgR, pl)
    img_l2r = warp(imgL.flip(3), pr.flip(3)).flip(3)
    img_l2r2l = warp(img_l2r, pl)
    rec_l = torch.sum(0.85 * SSIM(img_r2l, imgL) + 0.15 * torch.abs(img_r2l - imgL),
                      dim=1, keepdim=True) / 3
    rec_ll = torch.sum(0.85 * SSIM(img_l2r2l, imgL) + 0.15 * torch.abs(img_l2r2l - imgL),
                       dim=1, keepdim=True) / 3
    mask = mask & (rec_l < 0.5) & (rec_ll < 0.5)
    return pl, mask, rec_l


def build(backbone, maxdisp, ckpt):
    if backbone == "psmnet":
        from models.psmnet.stackhourglass import PSMNet
        model = PSMNet(maxdisp)
    else:
        from models.gwcnet.gwcnet import GwcNet_G
        model = GwcNet_G(maxdisp)
    model = nn.DataParallel(model).to(DEVICE)
    state = torch.load(ckpt, map_location="cpu")
    model.load_state_dict(state.get("model", state.get("state_dict", state)))
    model.eval()
    return model


def epe(pred, gt, mask):
    sel = mask & (gt > 0)
    if sel.sum() < 10:
        return float("nan")
    return float(torch.abs(pred - gt)[sel].mean())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--backbone", choices=["psmnet", "gwcnet"], required=True)
    ap.add_argument("--source_ckpt", required=True)
    ap.add_argument("--ft_ckpt", required=True)
    ap.add_argument("--datapath", required=True)
    ap.add_argument("--testlist", required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--agree_tau", type=float, default=1.0)
    ap.add_argument("--maxdisp", type=int, default=192)
    ap.add_argument("--num_workers", type=int, default=4)
    ap.add_argument("--device", default="auto", choices=["auto", "cuda", "cpu"])
    args = ap.parse_args()

    global DEVICE
    DEVICE = "cuda" if torch.cuda.is_available() and args.device != "cpu" else "cpu"
    if DEVICE == "cpu":
        torch.set_num_threads(int(os.environ.get("SLURM_CPUS_PER_TASK", os.cpu_count() or 8)))
    print(f"device={DEVICE} agree_tau={args.agree_tau}")

    ds = KITTIDataset(args.datapath, args.datapath, args.testlist, False)
    loader = DataLoader(ds, 1, shuffle=False, num_workers=args.num_workers)
    src = build(args.backbone, args.maxdisp, args.source_ckpt)
    ft = build(args.backbone, args.maxdisp, args.ft_ckpt)

    rows = []
    with torch.no_grad():
        for s in loader:
            imgL, imgR = s["left"].to(DEVICE), s["right"].to(DEVICE)
            gt = s["disparity"].to(DEVICE).unsqueeze(1)
            tp = int(s["top_pad"]) if not torch.is_tensor(s["top_pad"]) else int(s["top_pad"].item())
            rp = int(s["right_pad"]) if not torch.is_tensor(s["right_pad"]) else int(s["right_pad"].item())

            p1, m1, r1 = getmask(src, imgL, imgR)
            p2, m2, r2 = getmask(ft, imgL, imgR)
            if tp or rp:
                h, w = imgL.shape[2] - tp, imgL.shape[3] - rp
                c = (slice(None), slice(None), slice(tp, None), slice(0, w))
                p1, p2, m1, m2, r1, r2 = p1[c], p2[c], m1[c], m2[c], r1[c], r2[c]
                gt = gt[c]

            both = m1 & m2
            only1 = m1 & ~m2
            only2 = m2 & ~m1
            union = m1 | m2

            def rule(mode):
                f = p2.clone()
                f[only1] = p1[only1]
                if mode == "max":
                    f[both] = torch.maximum(p1[both], p2[both])
                elif mode == "min":
                    f[both] = torch.minimum(p1[both], p2[both])
                elif mode == "mean":
                    f[both] = (p1[both] + p2[both]) / 2
                elif mode.startswith("conf"):
                    mg = float(mode.split("_m")[1]) / 100.0
                    agree = both & (torch.abs(p1 - p2) <= args.agree_tau)
                    # default to ft; switch to pre only when its photometric
                    # residual is clearly smaller
                    pick1 = both & ~agree & (r1 < r2 - mg)
                    f[pick1] = p1[pick1]
                    f[agree] = (p1[agree] + p2[agree]) / 2
                return f

            oracle = torch.where(torch.abs(p1 - gt) <= torch.abs(p2 - gt), p1, p2)
            row = {
                "image": s["left_filename"][0],
                "pre": epe(p1, gt, m1),
                "ft": epe(p2, gt, m2),
                "ft_on_union": epe(p2, gt, union),
                "max": epe(rule("max"), gt, union),
                "min": epe(rule("min"), gt, union),
                "mean": epe(rule("mean"), gt, union),
                "conf_m0": epe(rule("conf_m0"), gt, union),
                "conf_m5": epe(rule("conf_m5"), gt, union),
                "conf_m10": epe(rule("conf_m10"), gt, union),
                "conf_m20": epe(rule("conf_m20"), gt, union),
                "oracle": epe(oracle, gt, union),
            }
            rows.append(row)

    os.makedirs(os.path.dirname(args.output), exist_ok=True)
    with open(args.output, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    print(f"images: {len(rows)}")
    for k in ("pre", "ft", "ft_on_union", "max", "min", "mean",
              "conf_m0", "conf_m5", "conf_m10", "conf_m20", "oracle"):
        v = [r[k] for r in rows if not np.isnan(r[k])]
        print(f"{k:12s} mean {np.mean(v):.3f}  median {np.median(v):.3f}")


if __name__ == "__main__":
    main()
