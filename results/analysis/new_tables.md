# Superseded file

This file was a hand-maintained snapshot during the first round of experiments.
All tables in the revision are now generated from the raw logs by

```bash
python src/analysis/make_revision_tables.py
```

and written to [`revision_tables.md`](revision_tables.md). Please use that file
as the single source of truth. In particular:

- the E6 values that were previously listed here as "held-out" were per-epoch
  results on the 160-image adaptation split, not on the 30 unseen evaluation
  images; the true held-out evaluations are in `results/new/e6_heldout/`;
- E12 dual-model results now include the paired Cityscapes test and the KITTI
  Raw batch-1 paired tests (`results/new/e12_pair/`);
- the foggy held-out results (`results/new/e8_weather_heldout/`) are included in
  `revision_tables.md`.
