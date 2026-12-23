# Checkpoints

Model weights are not included in this repository. The training and evaluation scripts expect pretrained SceneFlow checkpoints under `checkpoints/pretrained/` and optionally Stage-I/Stage-II checkpoints under `checkpoints/runs/` or `runs_new/`.

## Pretrained SceneFlow models

| Backbone | Expected filename |
|---|---|
| GwcNet | `gwcnet_g_sf_checkpoint_000015.ckpt` |
| PSMNet | `psmnet_pretrained_sceneflow_new.tar` |
| ACVNet | `acvnet_sceneflow.ckpt` |
| CoEx | `coex_checkpoint_000019.ckpt` |
| CFNet | `cfnet_sceneflow_pretraining.ckpt` |

`MANIFEST.csv` records the role and path of the pretrained and run checkpoints used in the original archive. Original run directory names such as `log_train_2026/...` in the manifest refer to the private archive layout and are preserved only as an index.

## Run checkpoints

- `paper_runs/` contains the per-epoch `test_result.txt` and configuration records of the original paper runs.
- `runs_new/` contains the corresponding records of the revision experiments.
- Checkpoint numbering in the training scripts is zero-based: `checkpoint_00000N.ckpt` is the model after epoch N+1.
