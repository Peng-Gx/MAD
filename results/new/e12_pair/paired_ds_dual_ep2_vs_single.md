# Paired per-image comparison: dual_ds_ep2 vs single_ds

- A = `results/new/e12_dual_generalization/drivingstereo_ep2/2026-12-15_14-40-03/test_result_single.txt`
- B = `paper_runs/table3_generalization/2026-04-14_20-25-28/test_result_single.txt`
- 291 common evaluation blocks, paired bootstrap (10000 resamples)
- one block = one test batch (run with --test_batch_size 1 for one image per block)

| metric | A | B | mean diff (A-B) | 95% CI | A better / worse | Wilcoxon p |
|---|---|---|---|---|---|---|
| D1 (%) | 5.736 | 3.0295 | 2.7065 | [2.3279, 3.1211] | 4 / 287 | 9.77e-49 |
| EPE (px) | 1.7912 | 1.2877 | 0.5035 | [0.4341, 0.5816] | 8 / 283 | 1.55e-48 |

Negative diff means A is better (lower error).
