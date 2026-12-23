# Paired per-image comparison: dual_ds_ep1 vs single_ds

- A = `results/new/e12_dual_generalization/drivingstereo_ep1/2026-12-15_14-40-03/test_result_single.txt`
- B = `paper_runs/table3_generalization/2026-04-14_20-25-28/test_result_single.txt`
- 291 common evaluation blocks, paired bootstrap (10000 resamples)
- one block = one test batch (run with --test_batch_size 1 for one image per block)

| metric | A | B | mean diff (A-B) | 95% CI | A better / worse | Wilcoxon p |
|---|---|---|---|---|---|---|
| D1 (%) | 3.4664 | 3.0295 | 0.4369 | [0.347, 0.5269] | 46 / 245 | 8.26e-30 |
| EPE (px) | 1.3436 | 1.2877 | 0.056 | [0.0353, 0.0748] | 71 / 220 | 2.54e-17 |

Negative diff means A is better (lower error).
