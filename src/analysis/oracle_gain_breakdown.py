"""Where does the dual-teacher oracle gain come from?

The oracle analysis (results/analysis/oracle_fusion_*.csv) shows that picking the
better teacher per pixel would cut pseudo-label EPE by 14-17% relative to ft-only.
That is evidence FOR the dual design: complementary information exists. This
script localises that gain so the paper can say where it lives instead of only
quoting an upper bound.

For every GT-valid pixel on the union mask we record
  err_pre, err_ft, err_oracle = min(err_pre, err_ft)
and group pixels by
  * region      : both / pre-only / ft-only
  * disagreement: |d_pre - d_ft| in [0,.5) [.5,1) [1,2) [2,5) [5,inf)
  * edge        : GT disparity jump >= 2 px (depth discontinuity) vs smooth
and report, per group: pixel share, fraction where pre wins, ft EPE, oracle EPE,
and the share of the total oracle gain.

Usage:
  python src/analysis/oracle_gain_breakdown.py --backbone gwcnet \
    --source_ckpt $PRETRAINED/gwcnet_g_sf_checkpoint_000015.ckpt \
    --ft_ckpt $RUNS/2026-03-22_14-34-37/checkpoint_000002.ckpt \
    --datapath $SCENEFLOW/kitti15 --testlist data/filenames/kitti1215/kitti15_train_all.txt \
    --output results/analysis/oracle_gain_gwcnet.csv --device cpu
"""
import argparse
import os

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

from datasets.kitti_dataset_1215 import KITTIDataset

DEVICE = "cuda"
BINS = [0.0, 0.5, 1.0, 2.0, 5.0, float("inf")]
BIN_LABELS = ["<0.5px", "0.5-1px", "1-2px", "2-5px", ">5px"]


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
    return pl, mask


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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--backbone", choices=["psmnet", "gwcnet"], required=True)
    ap.add_argument("--source_ckpt", required=True)
    ap.add_argument("--ft_ckpt", required=True)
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

    ds = KITTIDataset(args.datapath, args.datapath, args.testlist, False)
    loader = DataLoader(ds, 1, shuffle=False, num_workers=args.num_workers)
    source = build(args.backbone, args.maxdisp, args.source_ckpt)
    ft = build(args.backbone, args.maxdisp, args.ft_ckpt)

    # accumulators: group -> [pixels, pre_wins, err_ft_sum, err_oracle_sum]
    stats = {}

    def add(group, sel, e_pre, e_ft):
        if sel.sum() == 0:
            return
        s = stats.setdefault(group, np.zeros(4, dtype=np.float64))
        s[0] += float(sel.sum())
        s[1] += float((e_pre[sel] < e_ft[sel]).sum())
        s[2] += float(e_ft[sel].sum())
        s[3] += float(np.minimum(e_pre, e_ft)[sel].sum())

    with torch.no_grad():
        for smp in loader:
            imgL, imgR = smp["left"].to(DEVICE), smp["right"].to(DEVICE)
            gt = smp["disparity"].to(DEVICE).unsqueeze(1)
            tp = int(smp["top_pad"]) if not torch.is_tensor(smp["top_pad"]) else int(smp["top_pad"].item())
            rp = int(smp["right_pad"]) if not torch.is_tensor(smp["right_pad"]) else int(smp["right_pad"].item())
            p1, m1 = getmask(source, imgL, imgR)
            p2, m2 = getmask(ft, imgL, imgR)
            if tp or rp:
                h, w = imgL.shape[2] - tp, imgL.shape[3] - rp
                c = (slice(None), slice(None), slice(tp, None), slice(0, w))
                p1, p2, m1, m2, gt = p1[c], p2[c], m1[c], m2[c], gt[c]

            p1, p2, gt = p1[0, 0].cpu().numpy(), p2[0, 0].cpu().numpy(), gt[0, 0].cpu().numpy()
            m1, m2 = m1[0, 0].cpu().numpy(), m2[0, 0].cpu().numpy()
            valid = gt > 0
            both, only1, only2 = m1 & m2, m1 & ~m2, m2 & ~m1
            union = m1 | m2
            e_pre = np.abs(p1 - gt)
            e_ft = np.abs(p2 - gt)
            dis = np.abs(p1 - p2)

            for name, sel in (("both", both), ("pre_only", only1), ("ft_only", only2)):
                add(f"region:{name}", sel & valid, e_pre, e_ft)
            for i, label in enumerate(BIN_LABELS):
                sel = union & valid & (dis >= BINS[i]) & (dis < BINS[i + 1])
                add(f"disagree:{label}", sel, e_pre, e_ft)

            gx = np.zeros_like(gt)
            gx[:, 1:-1] = np.abs(gt[:, 2:] - gt[:, :-2])
            edge = np.zeros_like(valid)
            edge[:, 1:-1] = (valid[:, 1:-1] & valid[:, :-2] & valid[:, 2:] & (gx[:, 1:-1] >= 2))
            add("edge:jump>=2px", union & valid & edge, e_pre, e_ft)
            add("edge:smooth", union & valid & ~edge, e_pre, e_ft)

    total_gain = sum(s[2] - s[3] for s in stats.values())
    rows = []
    for g, s in stats.items():
        pixels, wins, eft, eor = s
        gain = eft - eor
        rows.append({
            "group": g,
            "pixels": int(pixels),
            "pixel_share": pixels / sum(x[0] for x in stats.values()),
            "pre_better_frac": wins / max(pixels, 1),
            "ft_epe": eft / max(pixels, 1),
            "oracle_epe": eor / max(pixels, 1),
            "gain": gain / max(pixels, 1),
            "total_gain_share": gain / max(total_gain, 1e-9),
        })

    os.makedirs(os.path.dirname(args.output), exist_ok=True)
    import csv
    with open(args.output, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    print(f"{'group':22s} {'pixels':>10s} {'share':>7s} {'pre win':>8s} "
          f"{'ft EPE':>7s} {'oracle':>7s} {'gain':>7s} {'gain share':>10s}")
    for r in sorted(rows, key=lambda r: -r["total_gain_share"]):
        print(f"{r['group']:22s} {r['pixels']:10d} {r['pixel_share']*100:6.1f}% "
              f"{r['pre_better_frac']*100:7.1f}% {r['ft_epe']:7.3f} {r['oracle_epe']:7.3f} "
              f"{r['gain']:7.3f} {r['total_gain_share']*100:9.1f}%")


if __name__ == "__main__":
    main()
