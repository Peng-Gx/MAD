# Paired per-image comparison: conf vs dual_max

- A = `./results/new/e1_pair/gwcnet_dual_conf/2026-12-14_07-16-05/test_result_single.txt`
- B = `./results/new/e1_pair/gwcnet_dual_ep8/2026-12-12_23-00-58/test_result_single.txt`
- 200 common evaluation blocks, paired bootstrap (10000 resamples)
- one block = one test batch (run with --test_batch_size 1 for one image per block)

| metric | A | B | mean diff (A-B) | 95% CI | A better / worse | Wilcoxon p |
|---|---|---|---|---|---|---|
| D1 (%) | 3.8966 | 3.9252 | -0.0286 | [-0.1875, 0.0805] | 101 / 98 | 0.821 |
| EPE (px) | 0.9921 | 0.9758 | 0.0162 | [-0.0084, 0.0554] | 99 / 101 | 0.512 |

Negative diff means A is better (lower error).
