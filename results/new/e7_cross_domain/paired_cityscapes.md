# Paired per-image comparison: baseline_C vs mad_C

- A = `results/new/e7_cross_domain/from_cityscapes_to_kitti_b1/2026-12-12_22-18-10/test_result_single.txt`
- B = `results/new/e7_cross_domain/mad_cityscapes_to_kitti_b1/2026-12-12_22-24-07/test_result_single.txt`
- 200 common evaluation blocks, paired bootstrap (10000 resamples)
- one block = one test batch (run with --test_batch_size 1 for one image per block)

| metric | A | B | mean diff (A-B) | 95% CI | A better / worse | Wilcoxon p |
|---|---|---|---|---|---|---|
| D1 (%) | 7.7266 | 4.9126 | 2.814 | [2.5185, 3.1003] | 3 / 197 | 3.43e-33 |
| EPE (px) | 1.4727 | 1.0865 | 0.3861 | [0.3184, 0.4598] | 3 / 197 | 3.01e-33 |

Negative diff means A is better (lower error).
