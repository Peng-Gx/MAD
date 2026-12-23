# Paired per-image comparison: conf vs single

- A = `./results/new/e1_pair/gwcnet_dual_conf/2026-12-14_07-16-05/test_result_single.txt`
- B = `./results/new/e1_pair/gwcnet_single_ep9/2026-12-12_22-55-46/test_result_single.txt`
- 200 common evaluation blocks, paired bootstrap (10000 resamples)
- one block = one test batch (run with --test_batch_size 1 for one image per block)

| metric | A | B | mean diff (A-B) | 95% CI | A better / worse | Wilcoxon p |
|---|---|---|---|---|---|---|
| D1 (%) | 3.8966 | 3.9375 | -0.041 | [-0.0941, 0.0134] | 125 / 75 | 0.000475 |
| EPE (px) | 0.9921 | 1.0085 | -0.0164 | [-0.0446, -0.0001] | 115 / 85 | 0.104 |

Negative diff means A is better (lower error).
