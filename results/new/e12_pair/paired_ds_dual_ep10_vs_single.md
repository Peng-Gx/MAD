# Paired per-image comparison: dual_ds_ep10 vs single_ds

- A = `results/new/e12_dual_generalization/drivingstereo/2026-12-15_14-23-41/test_result_single.txt`
- B = `paper_runs/table3_generalization/2026-04-14_20-25-28/test_result_single.txt`
- 291 common evaluation blocks, paired bootstrap (10000 resamples)
- one block = one test batch (run with --test_batch_size 1 for one image per block)

| metric | A | B | mean diff (A-B) | 95% CI | A better / worse | Wilcoxon p |
|---|---|---|---|---|---|---|
| D1 (%) | 4.4232 | 3.0295 | 1.3937 | [1.2715, 1.5169] | 11 / 280 | 1.21e-46 |
| EPE (px) | 1.6596 | 1.2877 | 0.3719 | [0.3431, 0.4016] | 7 / 284 | 6.67e-48 |

Negative diff means A is better (lower error).
