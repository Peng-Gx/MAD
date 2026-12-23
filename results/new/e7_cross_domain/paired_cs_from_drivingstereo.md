# Paired per-image comparison: base_D_CS vs mad_D_CS

- A = `./results/new/e7_cross_domain/from_drivingstereo/to_cityscapes/2026-12-12_21-42-26/test_result_single.txt`
- B = `paper_runs/table5_crossdomain/2026-04-15_02-27-23/test_result_single.txt`
- 382 common evaluation blocks, paired bootstrap (10000 resamples)
- one block = one test batch (run with --test_batch_size 1 for one image per block)

| metric | A | B | mean diff (A-B) | 95% CI | A better / worse | Wilcoxon p |
|---|---|---|---|---|---|---|
| D1 (%) | 4.9013 | 2.5313 | 2.3701 | [2.264, 2.4853] | 0 / 382 | 2.39e-64 |
| EPE (px) | 1.158 | 0.8978 | 0.2602 | [0.2365, 0.2865] | 11 / 371 | 1e-58 |

Negative diff means A is better (lower error).
