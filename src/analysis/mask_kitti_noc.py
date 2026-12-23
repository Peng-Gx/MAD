"""Target-domain non-occlusion mask quality on KITTI 2015 (dense annotations).

Why a separate script: `mask_aggregate.py` builds its ground-truth non-occlusion
mask from left/right sparse GT by LR consistency. On KITTI that is circular and
degenerate (the warped right GT is sparse, so the reference mask is almost
unrelated to the real occlusion annotation). KITTI 2015 ships a real annotation:

  disp_noc_0 > 0                 measured LiDAR point, non-occluded
  disp_occ_0 > 0                 measured or occluded (occluded pixels filled)
  disp_occ_0 > 0 & noc == 0      occluded pixel

So here the predicted mask (the Stage I rule, |D^{r->l} - D^l| < 1% D^l) is
scored against the annotation:

  recall / coverage on non-occluded = mean(M[noc_set])
  false-accept rate on occluded     = mean(M[occ_set])
  precision over annotated pixels   = |M & noc| / (|M & noc| + |M & occ|)
  base rate (all-valid reference)   = |noc| / |measured|

Usage:
  python src/analysis/mask_kitti_noc.py --backbone psmnet \
    --datapath $SCENEFLOW/kitti15 \
    --testlist data/filenames/kitti1215/kitti15_train_all_dual.txt \
    --loadckpt $PRETRAINED/psmnet_pretrained_sceneflow_new.tar \
    --output results/analysis/mask_kitti_noc_psmnet.csv --device cpu
"""
import argparse
import csv
import os

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from torchvision import transforms

DEVICE = "cuda"


def warp(x, disp):
    """Warp x (right view) to the left view; identical to the training rule."""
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
    model = nn.DataParallel(build_model(backbone, maxdisp)).to(DEVICE)
    state = torch.load(ckpt, map_location="cpu")
    model.load_state_dict(state.get("model", state.get("state_dict", state)))
    model.eval()
    return model


def read_list(path):
    rows = []
    for line in open(path):
        parts = line.split()
        if len(parts) >= 4:
            rows.append(parts[:4])
    return rows


def load_png16(path):
    return np.array(Image.open(path), dtype=np.float32)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--backbone", choices=["psmnet", "gwcnet"], required=True)
    ap.add_argument("--datapath", required=True)
    ap.add_argument("--testlist", required=True)
    ap.add_argument("--loadckpt", required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--maxdisp", type=int, default=192)
    ap.add_argument("--device", default="auto", choices=["auto", "cuda", "cpu"])
    args = ap.parse_args()

    global DEVICE
    DEVICE = "cuda" if torch.cuda.is_available() and args.device != "cpu" else "cpu"
    if DEVICE == "cpu":
        torch.set_num_threads(int(os.environ.get("SLURM_CPUS_PER_TASK", os.cpu_count() or 8)))
    print(f"device={DEVICE}")

    model = load_model(args.backbone, args.maxdisp, args.loadckpt)
    processed = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])

    rows = []
    for left, right, occ0, occ1 in read_list(args.testlist):
        noc0 = occ0.replace("disp_occ_0", "disp_noc_0")
        img_l = Image.open(os.path.join(args.datapath, left)).convert("RGB")
        img_r = Image.open(os.path.join(args.datapath, right)).convert("RGB")
        occ = load_png16(os.path.join(args.datapath, occ0))
        noc = load_png16(os.path.join(args.datapath, noc0))

        w, h = img_l.size
        top_pad = (32 - h % 32) % 32
        right_pad = (32 - w % 32) % 32
        tl = processed(img_l).numpy()
        tr = processed(img_r).numpy()
        tl = np.lib.pad(tl, ((0, 0), (top_pad, 0), (0, right_pad)), mode="constant")
        tr = np.lib.pad(tr, ((0, 0), (top_pad, 0), (0, right_pad)), mode="constant")
        occ = np.lib.pad(occ, ((top_pad, 0), (0, right_pad)), mode="constant")
        noc = np.lib.pad(noc, ((top_pad, 0), (0, right_pad)), mode="constant")

        img_l = torch.from_numpy(tl).unsqueeze(0).to(DEVICE)
        img_r = torch.from_numpy(tr).unsqueeze(0).to(DEVICE)
        occ = torch.from_numpy(occ).unsqueeze(0).unsqueeze(0).to(DEVICE)
        noc = torch.from_numpy(noc).unsqueeze(0).unsqueeze(0).to(DEVICE)

        with torch.no_grad():
            d_l = model(img_l, img_r)[0].unsqueeze(1)
            d_r = model(img_r.flip(3), img_l.flip(3))[0].unsqueeze(1).flip(3)
            d_r2l = warp(d_r, d_l)

        measured = occ > 0
        noc_set = measured & (noc > 0)
        occ_set = measured & ~(noc > 0)

        row = {"image": left, "measured_ratio": measured.float().mean().item()}
        row["base_rate"] = (noc_set.float().sum() / measured.float().sum()).item()
        for name, pred in (("1pct", torch.abs(d_r2l - d_l) < 0.01 * d_l),
                           ("1px", torch.abs(d_r2l - d_l) < 1.0)):
            m = pred & measured
            tp = (m & noc_set).float().sum().item()
            fp = (m & occ_set).float().sum().item()
            fn = (~m & noc_set).float().sum().item()
            row[f"{name}_precision"] = tp / (tp + fp + 1e-9)
            row[f"{name}_recall"] = tp / (tp + fn + 1e-9)
            row[f"{name}_false_accept_occ"] = (
                (m & occ_set).float().sum() / (occ_set.float().sum() + 1e-9)).item()
            row[f"{name}_coverage_measured"] = (
                m.float().sum() / measured.float().sum()).item()
            row[f"{name}_f1"] = 2 * row[f"{name}_precision"] * row[f"{name}_recall"] / (
                row[f"{name}_precision"] + row[f"{name}_recall"] + 1e-9)
        rows.append(row)

    os.makedirs(os.path.dirname(args.output), exist_ok=True)
    with open(args.output, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    print(f"images: {len(rows)}  output: {args.output}")
    print(f"annotated pixels per image: {np.mean([r['measured_ratio'] for r in rows]):.3f}")
    print(f"base rate (non-occluded / annotated): {np.mean([r['base_rate'] for r in rows]):.4f}")
    for name in ("1pct", "1px"):
        for key in ("precision", "recall", "f1", "false_accept_occ", "coverage_measured"):
            vals = [r[f"{name}_{key}"] for r in rows]
            print(f"{name}_{key}: {np.mean(vals):.4f} ± {np.std(vals):.4f}")


if __name__ == "__main__":
    main()
