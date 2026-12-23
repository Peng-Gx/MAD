"""Figure: the fine-tuned model is smoother at depth edges than the source model.

Produces a 1x5 panel figure for one KITTI 2015 image:
  left crop | GT (sparse) | source model | fine-tuned model | disparity profile
The profile cuts through the strongest annotated depth edge, so the jump that the
source model keeps and the fine-tuned model flattens is directly visible.

Usage:
  python src/analysis/fig_edge_sharpness.py --image training/image_2/000014_10.png \
    --datapath $SCENEFLOW/kitti15 \
    --source_ckpt $PRETRAINED/gwcnet_g_sf_checkpoint_000015.ckpt \
    --ft_ckpt $RUNS/2026-03-22_14-34-37/checkpoint_000002.ckpt \
    --output results/analysis/fig_edge_sharpness.png --device cpu
"""
import argparse
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
from PIL import Image
from torchvision import transforms

DEVICE = "cpu"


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
    ap.add_argument("--image", required=True)
    ap.add_argument("--datapath", required=True)
    ap.add_argument("--disp", default=None, help="defaults to disp_occ_0 of the same frame")
    ap.add_argument("--source_ckpt", required=True)
    ap.add_argument("--ft_ckpt", required=True)
    ap.add_argument("--backbone", default="gwcnet")
    ap.add_argument("--output", required=True)
    ap.add_argument("--crop_w", type=int, default=260)
    ap.add_argument("--crop_h", type=int, default=140)
    ap.add_argument("--device", default="cpu", choices=["cpu", "cuda"])
    args = ap.parse_args()

    global DEVICE
    DEVICE = args.device
    tf = transforms.Compose([transforms.ToTensor(),
                             transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])])
    img_l = Image.open(os.path.join(args.datapath, args.image)).convert("RGB")
    img_r = Image.open(os.path.join(args.datapath, args.image.replace("image_2", "image_3"))).convert("RGB")
    disp_path = args.disp or os.path.join(args.datapath, args.image.replace("image_2", "disp_occ_0"))
    gt = np.array(Image.open(disp_path), dtype=np.float32) / 256.0

    w, h = img_l.size
    tp, rp = (32 - h % 32) % 32, (32 - w % 32) % 32
    x = torch.from_numpy(np.lib.pad(tf(img_l).numpy(), ((0, 0), (tp, 0), (0, rp)))).unsqueeze(0).to(DEVICE)
    y = torch.from_numpy(np.lib.pad(tf(img_r).numpy(), ((0, 0), (tp, 0), (0, rp)))).unsqueeze(0).to(DEVICE)
    src = build(args.backbone, 192, args.source_ckpt)
    ft = build(args.backbone, 192, args.ft_ckpt)
    with torch.no_grad():
        dp = src(x, y)[0][0].cpu().numpy()[tp:, :w]
        df = ft(x, y)[0][0].cpu().numpy()[tp:, :w]

    # strongest annotated horizontal jump, away from the borders
    gx = np.zeros_like(gt)
    gx[:, 1:-1] = np.abs(gt[:, 2:] - gt[:, :-2])
    gx[:20, :] = 0
    gx[-20:, :] = 0
    gx[:, :20] = 0
    gx[:, -20:] = 0
    cy, cx = np.unravel_index(np.argmax(gx), gx.shape)
    y0 = int(np.clip(cy - args.crop_h // 2, 0, h - args.crop_h))
    x0 = int(np.clip(cx - args.crop_w // 2, 0, w - args.crop_w))
    sl = (slice(y0, y0 + args.crop_h), slice(x0, x0 + args.crop_w))

    vmax = max(20.0, float(np.percentile(gt[gt > 0], 99)))
    fig, axes = plt.subplots(1, 5, figsize=(18, 3.4), gridspec_kw={"width_ratios": [1, 1, 1, 1, 1.1]})
    axes[0].imshow(np.asarray(img_l)[sl])
    axes[0].set_title("left image", fontsize=9)
    axes[1].imshow(gt[sl], cmap="plasma", vmin=0, vmax=vmax)
    axes[1].set_title("GT (sparse LiDAR)", fontsize=9)
    axes[2].imshow(dp[sl], cmap="plasma", vmin=0, vmax=vmax)
    axes[2].set_title("source model (pre)", fontsize=9)
    axes[3].imshow(df[sl], cmap="plasma", vmin=0, vmax=vmax)
    axes[3].set_title("fine-tuned (ft)", fontsize=9)
    for a in axes[:4]:
        a.axhline(cy - y0, color="w", lw=0.6, ls="--")
        a.set_xticks([]); a.set_yticks([])

    row = cy
    xs = np.arange(max(0, cx - 80), min(w, cx + 80))
    axes[4].plot(xs, gt[row, xs], "k.", ms=3, label="GT")
    axes[4].plot(xs, dp[row, xs], lw=1.6, label="pre")
    axes[4].plot(xs, df[row, xs], lw=1.6, label="ft")
    axes[4].set_title(f"disparity profile (row {row})", fontsize=9)
    axes[4].legend(fontsize=7)
    axes[4].set_xlabel("x", fontsize=8)
    axes[4].set_ylabel("disparity (px)", fontsize=8)
    axes[4].grid(alpha=0.3)

    fig.suptitle("Depth-edge sharpness: source model keeps the jump, fine-tuned model smooths it",
                 fontsize=10)
    fig.tight_layout(rect=[0, 0, 1, 0.93])
    os.makedirs(os.path.dirname(args.output), exist_ok=True)
    fig.savefig(args.output, dpi=200)
    print("wrote", args.output)


if __name__ == "__main__":
    main()
