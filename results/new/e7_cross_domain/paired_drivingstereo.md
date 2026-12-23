# Paired per-image comparison: baseline_D vs mad_D

- A = `results/new/e7_cross_domain/from_drivingstereo_to_kitti_b1/2026-12-12_22-23-47/test_result_single.txt`
- B = `results/new/e7_cross_domain/mad_drivingstereo_to_kitti_b1/2026-12-12_22-30-45/test_result_single.txt`
- 200 common evaluation blocks, paired bootstrap (10000 resamples)
- one block = one test batch (run with --test_batch_size 1 for one image per block)

| metric | A | B | mean diff (A-B) | 95% CI | A better / worse | Wilcoxon p |
|---|---|---|---|---|---|---|
| D1 (%) | 10.0382 | 5.4521 | 4.5861 | [4.2601, 4.9137] | 4 / 196 | 4.99e-34 |
| EPE (px) | 1.7522 | 1.1494 | 0.6028 | [0.5272, 0.6841] | 2 / 198 | 1.88e-34 |

Negative diff means A is better (lower error).
