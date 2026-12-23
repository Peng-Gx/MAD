"""Boundary sharpness of the source model vs the fine-tuned model (KITTI 2015).

Motivation: visually the pre-trained model often looks sharper at depth edges than
the fine-tuned model, while the boundary EPE says the opposite. Both can be true:
sharpness (how much of the disparity jump survives) and accuracy (how close the
values are) are different quantities. This script measures sharpness directly.

For every GT disparity edge (|D_gt(x+1) - D_gt(x-1)| >= 2 px, both sides valid):
  jump_ratio = |D_pred(x+1) - D_pred(x-1)| / |D_gt(x+1) - D_gt(x-1)|
    1.0  -> jump preserved, <1 -> over-smoothed, >1 -> overshoot
  soft  = fraction of edge pixels with 0.2 < jump_ratio < 0.8 (partial transition)
Also reports the same quantities on dense image-gradient edges (no GT needed),
where only |grad D_pred| can be compared between the two models.

Usage:
  python src/analysis/edge_sharpness.py --backbone gwcnet \
    --source_ckpt $PRETRAINED/gwcnet_g_sf_checkpoint_000015.ckpt \
    --ft_ckpt $RUNS/2026-03-22_14-34-37/checkpoint_000002.ckpt \
    --datapath $SCENEFLOW/kitti15 \
    --testlist data/filenames/kitti1215/kitti15_train_all.txt \
    --output results/analysis/edge_sharpness_gwcnet.csv --device cpu
"""
import argparse
import csv
import os

import numpy as np
import torch
import torch.nn as nn
from PIL import Image
from torchvision import transforms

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
    model = nn.DataParallel(model).to(DEVICE)
    state = torch.load(ckpt, map_location="cpu")
    model.load_state_dict(state.get("model", state.get("state_dict", state)))
    model.eval()
    return model


def read_list(path):
    rows = []
    for line in open(path):
        parts = line.split()
        if len(parts) >= 3:
            rows.append(parts[:3])
    return rows


def load_disp(path, scale):
    # KITTI 2015 full-size disparity PNGs are stored * 256; DrivingStereo
    # full-size maps are stored * 128 (see DrivingStereoDataset.load_disp).
    return np.array(Image.open(path), dtype=np.float32) / scale


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--backbone", choices=["psmnet", "gwcnet"], required=True)
    ap.add_argument("--source_ckpt", required=True)
    ap.add_argument("--ft_ckpt", required=True)
    ap.add_argument("--datapath", required=True)
    ap.add_argument("--testlist", required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--maxdisp", type=int, default=192)
    ap.add_argument("--jump_min", type=float, default=2.0)
    ap.add_argument("--disp_scale", type=float, default=256.0)
    ap.add_argument("--device", default="auto", choices=["auto", "cuda", "cpu"])
    args = ap.parse_args()

    global DEVICE
    DEVICE = "cuda" if torch.cuda.is_available() and args.device != "cpu" else "cpu"
    if DEVICE == "cpu":
        torch.set_num_threads(int(os.environ.get("SLURM_CPUS_PER_TASK", os.cpu_count() or 8)))
    print(f"device={DEVICE}")

    source = build_model(args.backbone, args.maxdisp, args.source_ckpt)
    ft = build_model(args.backbone, args.maxdisp, args.ft_ckpt)
    tf = transforms.Compose([transforms.ToTensor(),
                             transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])])

    rows = []
    for left, right, disp in read_list(args.testlist):
        img_l = Image.open(os.path.join(args.datapath, left)).convert("RGB")
        img_r = Image.open(os.path.join(args.datapath, right)).convert("RGB")
        gt = load_disp(os.path.join(args.datapath, disp), args.disp_scale)
        w, h = img_l.size
        tp, rp = (32 - h % 32) % 32, (32 - w % 32) % 32
        tl = tf(img_l).numpy()
        tr = tf(img_r).numpy()
        tl = np.lib.pad(tl, ((0, 0), (tp, 0), (0, rp)), mode="constant")
        tr = np.lib.pad(tr, ((0, 0), (tp, 0), (0, rp)), mode="constant")
        gt = np.lib.pad(gt, ((tp, 0), (0, rp)), mode="constant")

        x = torch.from_numpy(tl).unsqueeze(0).to(DEVICE)
        y = torch.from_numpy(tr).unsqueeze(0).to(DEVICE)
        with torch.no_grad():
            dp = source(x, y)[0][0].cpu().numpy()
            df = ft(x, y)[0][0].cpu().numpy()
        dp = dp[tp:, :w]
        df = df[tp:, :w]
        gt = gt[tp:, :w]

        gx = np.zeros_like(gt)
        gx[:, 1:-1] = np.abs(gt[:, 2:] - gt[:, :-2])
        edge = np.zeros_like(gt, dtype=bool)
        edge[:, 1:-1] = ((gt[:, 1:-1] > 0) & (gt[:, :-2] > 0) & (gt[:, 2:] > 0)
                         & (gx[:, 1:-1] >= args.jump_min))

        def jump(img):
            j = np.zeros_like(img)
            j[:, 1:-1] = np.abs(img[:, 2:] - img[:, :-2])
            return j

        jp, jf = jump(dp), jump(df)
        row = {"image": left, "n_edges": int(edge.sum())}
        # GT-edge metrics need enough annotated jumps; KITTI's sparse GT often has
        # too few, in which case only the dense image-gradient numbers are filled.
        if edge.sum() >= 100:
            jg = gx
            sel = edge
            ratio_p = jp[sel] / jg[sel]
            ratio_f = jf[sel] / jg[sel]
            row.update({
                "gt_jump_mean": float(jg[sel].mean()),
                "pre_jump_ratio": float(ratio_p.mean()),
                "ft_jump_ratio": float(ratio_f.mean()),
                "pre_jump_ratio_med": float(np.median(ratio_p)),
                "ft_jump_ratio_med": float(np.median(ratio_f)),
                "pre_soft": float(((ratio_p > 0.2) & (ratio_p < 0.8)).mean()),
                "ft_soft": float(((ratio_f > 0.2) & (ratio_f < 0.8)).mean()),
                "pre_edge_epe": float(np.abs(dp[sel] - gt[sel]).mean()),
                "ft_edge_epe": float(np.abs(df[sel] - gt[sel]).mean()),
            })
        else:
            for k in ("gt_jump_mean", "pre_jump_ratio", "ft_jump_ratio", "pre_jump_ratio_med",
                      "ft_jump_ratio_med", "pre_soft", "ft_soft", "pre_edge_epe", "ft_edge_epe"):
                row[k] = float("nan")

        row["pre_all_epe"] = float(np.abs(dp[gt > 0] - gt[gt > 0]).mean()) if (gt > 0).any() else float("nan")
        row["ft_all_epe"] = float(np.abs(df[gt > 0] - gt[gt > 0]).mean()) if (gt > 0).any() else float("nan")

        # dense comparison on image-gradient edges (no GT dependence)
        img_gray = np.asarray(img_l.convert("L").resize((w, h)), dtype=np.float32)[:, :w]
        ig = np.zeros_like(img_gray)
        ig[:, 1:-1] = np.abs(img_gray[:, 2:] - img_gray[:, :-2])
        thr = np.quantile(ig, 0.98)
        isel = ig >= thr
        row["img_edge_pre_grad"] = float(jp[isel].mean())
        row["img_edge_ft_grad"] = float(jf[isel].mean())
        rows.append(row)

    os.makedirs(os.path.dirname(args.output), exist_ok=True)
    with open(args.output, "w", newline="") as f:
        wtr = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        wtr.writeheader()
        wtr.writerows(rows)

    def ms(k):
        v = [r[k] for r in rows if not np.isnan(r[k])]
        return f"{np.mean(v):.4f} ± {np.std(v):.4f}"

    print(f"images: {len(rows)}  edges/image: {np.mean([r['n_edges'] for r in rows]):.0f}")
    for k in ("gt_jump_mean", "pre_jump_ratio", "ft_jump_ratio", "pre_soft", "ft_soft",
              "pre_edge_epe", "ft_edge_epe", "pre_all_epe", "ft_all_epe",
              "img_edge_pre_grad", "img_edge_ft_grad"):
        print(f"{k:20s} {ms(k)}")


if __name__ == "__main__":
    main()
