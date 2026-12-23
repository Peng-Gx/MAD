# Is the dual model necessary? (GwcNet, KITTI 2015, 200 images)

## 1. Overall

- images: 200
- dual better on 124 / 200 images
- mean ΔD1 (dual − single): -0.012 points, median -0.039
- worst regression +11.46, best gain -3.28

## 2. Gain vs image difficulty (sorted by single-model D1)

| group | n | mean single D1 | mean dual D1 | mean ΔD1 |
|---|---|---|---|---|
| hardest 10% | 20 | 11.69 | 12.13 | +0.437 |
| hardest 25% | 50 | 8.22 | 8.31 | +0.086 |
| middle | 100 | 3.07 | 3.00 | -0.073 |
| easiest 25% | 50 | 1.39 | 1.40 | +0.012 |

## 3. Gain vs source-model reliability on the same image

Quartiles of the pre-trained model's per-image EPE (`pre_epe_all`).

| group | n | pre EPE | mean ΔD1 | dual better |
|---|---|---|---|---|
| pre error Q1 (best source) | 50 | 1.23 | -0.055 | 35/50 |
| Q2 | 50 | 1.50 | -0.074 | 33/50 |
| Q3 | 50 | 1.81 | -0.042 | 31/50 |
| Q4 (worst source) | 50 | 4.42 | +0.121 | 25/50 |

## 4. Cross-backbone (paper Table 6)

| backbone | pre-trained D1 | +single | +dual | dual gain |
|---|---|---|---|---|
| PSMNet | 28.20 | 4.52 | 4.46 | +0.06 |
| GwcNet | 12.83 | 3.94 | 3.93 | +0.01 |
| ACVNet | 11.44 | 3.66 | 3.59 | +0.07 |
| CoEx | 14.57 | 4.38 | 4.24 | +0.14 |
| CFNet | 5.76 | 4.01 | 3.88 | +0.13 |

Spearman correlation between pre-trained D1 and dual gain: -0.20 (n=5).

