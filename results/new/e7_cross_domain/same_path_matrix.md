# Same-path cross-domain comparison (GwcNet, D1-all % / EPE px)

Each model is adapted on the row domain and tested on the column domain.
Baseline = Stage I with an all-ones non-occlusion mask (no mask guidance);
MAD = full two-stage model used in the paper's Tables 3/5 (single-model Stage II).

## Baseline

| adapt \ test | KITTI 2015 | Cityscapes | DrivingStereo |
|---|---|---|---|
| kitti_raw | 5.872 / 1.141 | 2.765 / 0.879 | 8.569 / 1.988 |
| cityscapes | 7.727 / 1.473 | 2.526 / 0.78 | 15.224 / 3.815 |
| drivingstereo | 10.038 / 1.752 | 4.901 / 1.158 | 9.669 / 2.809 |

## MAD

| adapt \ test | KITTI 2015 | Cityscapes | DrivingStereo |
|---|---|---|---|
| kitti_raw | 4.059 / 0.996 | 2.638 / 0.873 | 5.954 / 1.619 |
| cityscapes | 4.913 / 1.087 | 2.467 / 0.833 | 6.127 / 1.755 |
| drivingstereo | 5.453 / 1.149 | 2.531 / 0.898 | 3.03 / 1.288 |

## Delta D1 (MAD − Baseline, negative is better)

| adapt \ test | KITTI 2015 | Cityscapes | DrivingStereo |
|---|---|---|---|
| kitti_raw | -1.813 | -0.127 | -2.615 |
| cityscapes | -2.814 | -0.059 | -9.097 |
| drivingstereo | -4.585 | -2.37 | -6.639 |

_Empty cells are the baseline tests still queued on gpuA800._

## Paired per-image test on KITTI 2015 (MAD vs Baseline)

| adapt | baseline D1 | MAD D1 | ΔD1 (base − MAD) | 95% CI | MAD better | Wilcoxon p |
|---|---|---|---|---|---|---|
| kitti_raw | 5.8722 | 4.1371 | 1.7351 | [1.4939, 1.9824] | 199 / 200 images | 2.8e-33 |
| cityscapes | 7.7266 | 4.9126 | 2.814 | [2.5185, 3.1003] | 197 / 200 images | 3.4e-33 |
| drivingstereo | 10.0382 | 5.4521 | 4.5861 | [4.2601, 4.9137] | 196 / 200 images | 5e-34 |
