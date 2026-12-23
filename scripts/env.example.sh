#!/usr/bin/env bash
# Source from the repository root: source scripts/env.example.sh
export MAD_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export SCENEFLOW="$MAD_ROOT/data/datasets/SceneFlow"
export KITTI_RAW="$MAD_ROOT/data/datasets/Datasets/KITTI_raw"
export CITYSCAPES="$MAD_ROOT/data/datasets/Datasets/Cityscapes"
export DRIVINGSTEREO="$MAD_ROOT/data/datasets/Datasets/DrivingStereo"
export PYTHONPATH="$MAD_ROOT:${PYTHONPATH:-}"
