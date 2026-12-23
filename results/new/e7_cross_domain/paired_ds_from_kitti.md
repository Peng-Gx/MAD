# Paired per-image comparison: base_K_DS vs mad_K_DS

- A = `results/new/e7_cross_domain/from_kitti/to_drivingstereo/2026-12-12_21-42-18/test_result_single.txt`
- B = `paper_runs/table5_crossdomain/2026-04-15_02-05-20/test_result_single.txt`
- 291 common evaluation blocks, paired bootstrap (10000 resamples)
- one block = one test batch (run with --test_batch_size 1 for one image per block)

| metric | A | B | mean diff (A-B) | 95% CI | A better / worse | Wilcoxon p |
|---|---|---|---|---|---|---|
| D1 (%) | 8.5686 | 5.9543 | 2.6142 | [2.4229, 2.8157] | 18 / 273 | 3.88e-47 |
| EPE (px) | 1.9875 | 1.6188 | 0.3687 | [0.3276, 0.4105] | 21 / 270 | 3.73e-43 |

Negative diff means A is better (lower error).
