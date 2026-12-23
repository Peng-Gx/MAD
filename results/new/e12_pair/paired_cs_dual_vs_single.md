# Paired per-image comparison: dual_cityscapes vs single_cityscapes

- A = `results/new/e12_dual_generalization/cityscapes/2026-12-14_18-00-10/test_result_single.txt`
- B = `paper_runs/table3_generalization/2026-04-14_17-07-32/test_result_single.txt`
- 382 common evaluation blocks, paired bootstrap (10000 resamples)
- one block = one test batch (run with --test_batch_size 1 for one image per block)

| metric | A | B | mean diff (A-B) | 95% CI | A better / worse | Wilcoxon p |
|---|---|---|---|---|---|---|
| D1 (%) | 2.3903 | 2.4668 | -0.0765 | [-0.0926, -0.0616] | 253 / 129 | 2.54e-18 |
| EPE (px) | 0.8361 | 0.8333 | 0.0028 | [-0.0002, 0.0056] | 162 / 220 | 6.59e-05 |

Negative diff means A is better (lower error).
