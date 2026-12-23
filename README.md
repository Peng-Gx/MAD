# MAD: Mask-Guided and Dual-Model Self-Training for Unsupervised Domain Adaptation in Stereo Matching

This repository contains the training, evaluation, and analysis code for **MAD**, a two-stage unsupervised domain adaptation framework for stereo matching.

- **Stage I (mask-guided adaptation):** uses the source model's left-right consistency as a non-occlusion prior and applies mask-weighted self-supervised fine-tuning on unlabeled target-domain images.
- **Stage II (dual-model self-training):** filters pseudo-labels with multi-level consistency checks, fuses pseudo-labels from a fine-tuned teacher and the source teacher, and trains the student with high-confidence pseudo-labels.

The code supports five stereo backbones: PSMNet, GwcNet, ACVNet, CoEx, and CFNet, and includes the analysis scripts used for the tables and figures in the paper.

## Repository layout

```
.
├── src/
│   ├── stage1/<backbone>/          # Stage-I scripts: baseline, mask, baseline_hard, mask_no_hard
│   ├── stage2/<backbone>/          # Stage-II scripts: ft_only, dual, source_only, fusion/filtering variants
│   ├── eval/                       # Evaluation and mask-analysis scripts
│   └── analysis/                   # Pseudo-label, fusion, boundary, statistical, and table-generation scripts
├── models/                         # Stereo backbones (PSMNet, GwcNet, ACVNet, CoEx, CFNet)
├── datasets/                       # Dataset loaders for KITTI, KITTI Raw, CityScapes, DrivingStereo, SceneFlow
├── utils/                          # Metrics, experiment utilities, visualization helpers
├── configs/
│   ├── paper/                      # Sanitized configurations of the original paper runs
│   └── new/                        # Sanitized configurations of the revision experiments
├── data/
│   ├── filenames/                  # File lists for all datasets
│   └── splits/                     # Held-out splits (KITTI 160/30, foggy 80/20, etc.)
├── paper_runs/                     # Per-epoch result logs of the original paper runs
├── runs_new/                       # Result logs of the revision experiments
├── results/                        # Aggregated result tables, CSVs, and analysis figures
├── checkpoints/
│   ├── MANIFEST.csv                # Run-to-checkpoint index
│   └── README.md                   # Pretrained checkpoint names and setup notes
├── scripts/env.example.sh          # Environment variables for local runs
├── requirements.txt
└── REPRODUCE.md                    # Table/figure-to-command mapping
```

## Installation

We recommend Python 3.8+ and a CUDA-enabled PyTorch installation. From the repository root:

```bash
pip install -r requirements.txt
source scripts/env.example.sh
```

The training scripts use `torch.utils.data.DataLoader`, `torch.nn.DataParallel`, `tensorboardX`, `opencv-python`, and `timm` (used by CoEx). If your PyTorch/CUDA version requires a specific wheel, install PyTorch first from its official index and then install the remaining packages.

## Data and pretrained checkpoints

The datasets are not redistributed in this repository. Download them from their official websites and place them under `data/datasets/`:

```
data/datasets/
├── SceneFlow/
│   ├── kitti15/
│   ├── kitti12/
│   └── ...
└── Datasets/
    ├── KITTI_raw/
    ├── Cityscapes/
    └── DrivingStereo/
```

The file lists in `data/filenames/` use paths relative to these dataset roots (for example, `training/image_2/000000_10.png`). The evaluation scripts use `SCENEFLOW` for the KITTI 2015/2012 test roots; `scripts/env.example.sh` sets it to `data/datasets/SceneFlow`.

Pretrained SceneFlow checkpoints are not included. Place the five pretrained models under `checkpoints/pretrained/` using the following names (see `checkpoints/README.md` for details):

- `gwcnet_g_sf_checkpoint_000015.ckpt`
- `psmnet_pretrained_sceneflow_new.tar`
- `acvnet_sceneflow.ckpt`
- `coex_checkpoint_000019.ckpt`
- `cfnet_sceneflow_pretraining.ckpt`

The configuration files in `configs/` are sanitized copies of the exact run configuration records; local dataset/checkpoint paths have been rewritten to `data/...` and `./checkpoints/...`. They are provided as reproducibility records, not as a launcher format: the training and evaluation scripts take standard command-line arguments (see below and `--help`).

## Quick start

Run from the repository root after sourcing `scripts/env.example.sh`. The example below uses GwcNet with the KITTI Raw target adaption configuration and the KITTI 2015 transductive evaluation protocol.

### Stage I: mask-guided fine-tuning

```bash
python src/stage1/gwcnet/mask.py \
  --dataset kitti_raw \
  --datapath data/datasets/Datasets/KITTI_raw \
  --datapath_another data/datasets/SceneFlow/kitti12 \
  --testdataset kitti \
  --trainlist data/filenames/kitti_raw/eigen_train_files_sub10.txt \
  --testlist data/filenames/kitti1215/kitti15_train_all.txt \
  --batch_size 4 --test_batch_size 4 --num_workers 4 \
  --lr 0.001 --epochs 1 --lrepochs 50:5 \
  --logdir runs/gwcnet_stage1_mask \
  --loadckpt checkpoints/pretrained/gwcnet_g_sf_checkpoint_000015.ckpt \
  --seed 42 --save_freq 1 --cuda --finetune
```

The Stage-I non-occlusion mask is obtained from the pretrained source model's left-right consistency; no target labels are used. Setting `--resume` continues from the latest checkpoint in `--logdir`.

### Stage II: single- or dual-model self-training

Use the Stage-I checkpoint as the fine-tuned teacher (`--loadtchckpt2`) and the pretrained model as the source teacher (`--loadtchckpt` / `--loadstuckpt`):

```bash
python src/stage2/gwcnet/dual.py \
  --dataset kitti \
  --datapath data/datasets/SceneFlow/kitti15 \
  --datapath_another data/datasets/SceneFlow/kitti12 \
  --testdataset kitti \
  --trainlist data/filenames/kitti1215/kitti15_train_all.txt \
  --testlist data/filenames/kitti1215/kitti15_train_all.txt \
  --batch_size 4 --test_batch_size 4 --num_workers 4 \
  --lr 0.0002 --epochs 10 --lrepochs 10:10 \
  --logdir runs/gwcnet_stage2_dual \
  --loadtchckpt checkpoints/pretrained/gwcnet_g_sf_checkpoint_000015.ckpt \
  --loadtchckpt2 runs/gwcnet_stage1_mask/<timestamp>/checkpoint_000000.ckpt \
  --loadstuckpt checkpoints/pretrained/gwcnet_g_sf_checkpoint_000015.ckpt \
  --seed 42 --save_freq 1 --cuda --finetune
```

Replace `dual.py` with `ft_only.py` for single-model self-training, or use the variant scripts (`source_only.py`, `dual_mean.py`, `dual_min.py`, `dual_conf.py`, and the `dual_*` filtering variants) for the ablation configurations. For PSMNet, ACVNet, CoEx, and CFNet, use the corresponding directory under `src/stage1/` and `src/stage2/`.

### Evaluation

Per-epoch metrics are written to `test_result.txt` in the run log directory. Standalone evaluation scripts are under `src/eval/`:

```bash
python src/eval/test_gwcnet.py --help
```

## Reproducing the paper tables and analyses

See `REPRODUCE.md` for a mapping from each table/figure to its analysis script and result files. The summary tables can be regenerated from the included metadata without retraining:

```bash
python src/analysis/make_revision_tables.py
python src/analysis/make_epoch_figure.py
python src/analysis/significance.py
```

These scripts use `MAD_ROOT` if set, and otherwise resolve the repository root from their own path.

## Protocol notes

- **Transductive KITTI protocol:** in the main KITTI 2015 results, adaptation and evaluation use the same 200 training images, and the reported checkpoint is the best epoch selected by D1-all on that split. This follows the transductive protocol used in prior stereo UDA work and is stated explicitly in the paper. Last-epoch (label-free) and held-out results are reported separately in `results/analysis/revision_tables.md` (Table 18 of the paper).
- **Held-out evaluation:** `data/splits/kitti15_train160.txt` and `data/splits/kitti15_eval30.txt` define the KITTI 160/30 split; `data/splits/drivingstereo_*_{train80,test20}.txt` define the weather held-out splits.
- **Checkpoints:** `runs_new/` and `paper_runs/` contain per-epoch result logs and sanitized configuration records, but not model weights. See `checkpoints/README.md`.

## License and citation

This project is released under the MIT License (see `LICENSE`). If you use this code, please cite the MAD paper.
