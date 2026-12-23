# Paired per-image comparison: base_C_CS vs mad_C_CS

- A = `./results/new/e7_cross_domain/from_cityscapes/to_cityscapes/2026-12-12_21-42-18/test_result_single.txt`
- B = `paper_runs/table3_generalization/2026-04-14_17-07-32/test_result_single.txt`
- 382 common evaluation blocks, paired bootstrap (10000 resamples)
- one block = one test batch (run with --test_batch_size 1 for one image per block)

| metric | A | B | mean diff (A-B) | 95% CI | A better / worse | Wilcoxon p |
|---|---|---|---|---|---|---|
| D1 (%) | 2.526 | 2.4668 | 0.0592 | [0.0259, 0.0916] | 153 / 229 | 7.27e-06 |
| EPE (px) | 0.7797 | 0.8333 | -0.0536 | [-0.0613, -0.0478] | 368 / 14 | 2.86e-59 |

Negative diff means A is better (lower error).
