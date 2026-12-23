# Paired per-image comparison: dual_kitti_raw_ep1 vs single_kitti_raw

- A = `results/new/e12_pair/dual_kitti_raw_ep1/2026-12-15_14-39-52/test_result_single.txt`
- B = `paper_runs/table3_generalization/2026-04-01_17-22-36/test_result_single.txt`
- 200 common evaluation blocks, paired bootstrap (10000 resamples)
- one block = one test batch (run with --test_batch_size 1 for one image per block)

| metric | A | B | mean diff (A-B) | 95% CI | A better / worse | Wilcoxon p |
|---|---|---|---|---|---|---|
| D1 (%) | 4.1484 | 4.1371 | 0.0113 | [-0.0694, 0.1373] | 133 / 67 | 3.76e-06 |
| EPE (px) | 1.0004 | 0.9911 | 0.0092 | [0.0022, 0.0177] | 103 / 97 | 0.228 |

Negative diff means A is better (lower error).
