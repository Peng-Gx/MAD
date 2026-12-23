# Paired per-image comparison: base_C_DS vs mad_C_DS

- A = `results/new/e7_cross_domain/from_cityscapes/to_drivingstereo/2026-12-12_21-42-26/test_result_single.txt`
- B = `paper_runs/table5_crossdomain/2026-04-15_02-08-10/test_result_single.txt`
- 291 common evaluation blocks, paired bootstrap (10000 resamples)
- one block = one test batch (run with --test_batch_size 1 for one image per block)

| metric | A | B | mean diff (A-B) | 95% CI | A better / worse | Wilcoxon p |
|---|---|---|---|---|---|---|
| D1 (%) | 15.224 | 6.1267 | 9.0973 | [8.7525, 9.4554] | 0 / 291 | 1.8e-49 |
| EPE (px) | 3.8153 | 1.7553 | 2.06 | [1.9479, 2.1805] | 0 / 291 | 1.8e-49 |

Negative diff means A is better (lower error).
