# Reproducing MAD results

This document maps the tables and figures of the revised manuscript to the code, configuration records, and analysis outputs included in this repository. The table numbers refer to the revised manuscript.

## Environment

```bash
source scripts/env.example.sh
```

The datasets, pretrained checkpoints, and model weights are not included in this repository; see `README.md` and `checkpoints/README.md` for the expected layout.

## 1. Main results (Tables 6–10)

| Paper item | Code / metadata | Output |
|---|---|---|
| Table 6: KITTI 2015 comparison | Stage-II scripts in `src/stage2/<backbone>/`; run records in `configs/paper/table2_kitti/` and `paper_runs/table2_kitti/` | `results/paper/paper_metrics.csv` |
| Table 7: cross-dataset generalization | Stage-I/II scripts; `configs/paper/table3_generalization/`, `paper_runs/table3_generalization/` | `results/paper/paper_metrics.csv` |
| Table 8: weather conditions | Same pipeline; `configs/paper/table4_weather/`, `paper_runs/table4_weather/` | `results/paper/paper_metrics.csv` |
| Table 9: held-out foggy split | `src/analysis/make_revision_tables.py`; run records in `runs_new/phase2b1_*` | `results/new/e8_weather_heldout/` |
| Table 10: same-path 3×3 transfer matrix | `python src/analysis/cross_domain_matrix.py` | `results/new/e7_cross_domain/same_path_matrix.{md,csv}` |

The original paper tables use the Stage-II **single-model** configuration; the dual-model counterparts are reported in Table 14.

## 2. Mask and pseudo-label analyses (Tables 2–4, 13, 15–16)

| Paper item | Reproduction command | Output |
|---|---|---|
| Table 2: mask precision examples | `python src/eval/mask_analysis.py` (requires checkpoint and data) | `results/paper/table1_samples.csv` |
| Table 3: aggregate mask precision/recall/coverage | `python src/analysis/mask_aggregate.py --help`; `python src/analysis/mask_kitti_noc.py --help` | `results/analysis/mask_sceneflow_psmnet.csv`, `mask_kitti_noc_{gwcnet,psmnet}.csv` |
| Table 4: boundary and homogeneous errors | `python src/analysis/boundary_error.py --help` | `results/analysis/cityscapes_boundary.csv`, `edge_sharpness_*.csv` |
| Table 13: teacher-source comparison | Included in `make_revision_tables.py`; records in `runs_new/e2_source_only/` | `results/analysis/revision_tables.md` |
| Table 15: pseudo-label regions and matched-count control | `python src/analysis/pseudo_label_stats.py --help` | `results/analysis/pseudo_labels_{gwcnet,psmnet}/` |
| Table 16: fusion rules and per-pixel oracle | `python src/analysis/oracle_fusion.py --help`; `python src/analysis/fusion_rules.py --help` | `results/analysis/{oracle_fusion,fusion_rules}_*.csv` |

## 3. Ablations and statistical analyses (Tables 11–12, 14, 17–18; Figures 6–7)

| Paper item | Reproduction command / metadata | Output |
|---|---|---|
| Tables 11–12, 14, 17–18 | `python src/analysis/make_revision_tables.py` | `results/analysis/revision_tables.md` |
| Three-seed statistics and paired t-tests | `python src/analysis/significance.py` | `results/new/e1_repeats/{per_seed.csv,summary.csv,paired_tests.md}` |
| Per-image paired tests | `python src/analysis/image_paired_test.py --help` | `results/new/e1_pair/`, `results/new/e12_pair/` |
| KITTI Raw ↔ KITTI 2015 overlap check | `python src/analysis/overlap_check.py --help` | `results/analysis/overlap_kitti2015_vs_raw.csv` |
| Figure 7: D1-all vs. epoch curves | `python src/analysis/make_epoch_figure.py` | `results/analysis/fig_epoch_curves.{pdf,png}` |
| Figure 6: Cityscapes ablation visualization | `python src/analysis/make_fig6.py` (requires the run visual outputs and dataset images) | Generated under the configured output directory |

## 4. Run metadata

- `paper_runs/<table>/<run>/` contains the sanitized configuration (`config.txt`), training script copy, and per-epoch `test_result.txt`/`train_result.txt` for the original paper runs.
- `runs_new/<experiment>/<variant>/<run>/` contains the corresponding metadata for the revision experiments (three-seed repeats, source-only teacher, mask × hard-mining isolation, filtering/fusion ablations, held-out splits, foggy held-out, dual-model cross-domain runs, and confidence fusion).
- `checkpoints/MANIFEST.csv` maps roles to checkpoint paths used in the original archive. The actual checkpoint files are not included.

## 5. Protocol notes

- KITTI 2015 adaptation and evaluation use the same 200 training images in the transductive protocol; the reported checkpoint is the best epoch selected by D1-all on that split. `Table 18` also reports label-free last-epoch results and a 160/30 held-out split.
- The original weather subsets used the same list for adaptation and evaluation; the foggy 80/20 held-out experiment in `Table 9` evaluates on unseen images.
- For the 2×2 isolation study, `baseline` uses `M_hard = 1`, `+ Non-occ mask` enables both masks, and `mask_no_hard`/`baseline_hard` separate the two factors; see `src/stage1/gwcnet/{baseline,baseline_hard,mask,mask_no_hard}.py`.
- More implementation details are in the paper (Appendix A).
