# Paired per-image comparison: dual_kitti_raw_ep2 vs single_kitti_raw

- A = `results/new/e12_pair/dual_kitti_raw_ep2/2026-12-15_14-46-50/test_result_single.txt`
- B = `paper_runs/table3_generalization/2026-04-01_17-22-36/test_result_single.txt`
- 200 common evaluation blocks, paired bootstrap (10000 resamples)
- one block = one test batch (run with --test_batch_size 1 for one image per block)

| metric | A | B | mean diff (A-B) | 95% CI | A better / worse | Wilcoxon p |
|---|---|---|---|---|---|---|
| D1 (%) | 4.2383 | 4.1371 | 0.1012 | [0.0106, 0.2183] | 106 / 94 | 0.799 |
| EPE (px) | 1.0153 | 0.9911 | 0.0241 | [0.0139, 0.0369] | 63 / 137 | 5.39e-11 |

Negative diff means A is better (lower error).
