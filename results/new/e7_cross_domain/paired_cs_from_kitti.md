# Paired per-image comparison: base_K_CS vs mad_K_CS

- A = `./results/new/e7_cross_domain/from_kitti/to_cityscapes/2026-12-12_21-42-18/test_result_single.txt`
- B = `paper_runs/table5_crossdomain/2026-04-15_02-10-17/test_result_single.txt`
- 382 common evaluation blocks, paired bootstrap (10000 resamples)
- one block = one test batch (run with --test_batch_size 1 for one image per block)

| metric | A | B | mean diff (A-B) | 95% CI | A better / worse | Wilcoxon p |
|---|---|---|---|---|---|---|
| D1 (%) | 2.7647 | 2.6382 | 0.1265 | [0.1094, 0.1439] | 63 / 319 | 1.07e-37 |
| EPE (px) | 0.8793 | 0.8734 | 0.0059 | [0.0013, 0.0112] | 166 / 216 | 0.00243 |

Negative diff means A is better (lower error).
