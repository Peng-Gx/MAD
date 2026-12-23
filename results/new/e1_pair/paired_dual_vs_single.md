# Paired per-image comparison: dual vs single

- A = `results/new/e1_pair/gwcnet_dual_ep8/2026-12-12_23-00-58/test_result_single.txt`
- B = `results/new/e1_pair/gwcnet_single_ep9/2026-12-12_22-55-46/test_result_single.txt`
- 200 common evaluation blocks, paired bootstrap (10000 resamples)
- one block = one test batch (run with --test_batch_size 1 for one image per block)

| metric | A | B | mean diff (A-B) | 95% CI | A better / worse | Wilcoxon p |
|---|---|---|---|---|---|---|
| D1 (%) | 3.9252 | 3.9375 | -0.0124 | [-0.1123, 0.1285] | 124 / 73 | 0.00251 |
| EPE (px) | 0.9758 | 1.0085 | -0.0327 | [-0.0972, 0.0026] | 115 / 85 | 0.0246 |

Negative diff means A is better (lower error).
