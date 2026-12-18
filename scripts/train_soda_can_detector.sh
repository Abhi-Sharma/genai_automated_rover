#!/usr/bin/env bash
set -euo pipefail

project_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
dataset_yaml="${project_root}/datasets/soda_can/data.yaml"
hub_dir="${YOLOV5_REPO:-$(python3 -c 'import torch; print(torch.hub.get_dir())')/ultralytics_yolov5_master}"

if [[ ! -f "${dataset_yaml}" ]]; then
  echo "Missing dataset config: ${dataset_yaml}" >&2
  exit 2
fi
if [[ ! -f "${hub_dir}/train.py" ]]; then
  echo "Cached YOLOv5 train.py was not found at ${hub_dir}." >&2
  echo "Set YOLOV5_REPO to a local YOLOv5 checkout directory." >&2
  exit 2
fi
if [[ ! -d "${project_root}/datasets/soda_can/images/train" || ! -d "${project_root}/datasets/soda_can/images/val" ]]; then
  echo "Add labeled images under datasets/soda_can/images/{train,val} first." >&2
  exit 2
fi

python3 "${hub_dir}/train.py" \
  --img 640 --batch 16 --epochs "${EPOCHS:-100}" \
  --data "${dataset_yaml}" --weights yolov5s.pt \
  --project "${project_root}/runs/train" --name soda_can
