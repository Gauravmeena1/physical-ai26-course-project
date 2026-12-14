#!/usr/bin/env bash
# Train an ACT policy on the cutlery dataset with lerobot-train.
#
# Run from the repository root, in the general environment (make install-gen):
#   bash training/train_act.sh                      # ACT v1, the exact run we did
#   STEPS=200 RUN_NAME=act_smoke WANDB=disabled bash training/train_act.sh   # quick test
#
# Every setting below can be overridden with an environment variable.
set -euo pipefail

DATASET_REPO=${DATASET_REPO:-nirzu97/cutlery-arrange-dataset-final}
DATASET_REVISION=${DATASET_REVISION:-1b549f0890471408f8ae7c507f809eb15f60bb3a}
DATASET_ROOT=${DATASET_ROOT:-datasets/${DATASET_REPO}}

# v1: the 87 recorded episodes minus the 13 that Feng-Dian marked as failed in the
# visualizer (44 46 53 58 61 64 67 68 70 71 80 81 83) -> 74 episodes, 106930 frames.
# Set EPISODES="" to train on every episode of the dataset (e.g. a small test dataset).
EPISODES=${EPISODES-"[0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,17,18,19,20,21,22,23,24,25,26,27,28,29,30,31,32,33,34,35,36,37,38,39,40,41,42,43,45,47,48,49,50,51,52,54,55,56,57,59,60,62,63,65,66,69,72,73,74,75,76,77,78,79,82,84,85,86]"}

RUN_NAME=${RUN_NAME:-act_cutlery_v1}
STEPS=${STEPS:-100000}
SAVE_FREQ=${SAVE_FREQ:-10000}
BATCH_SIZE=${BATCH_SIZE:-16}
NUM_WORKERS=${NUM_WORKERS:-8}
CHUNK_SIZE=${CHUNK_SIZE:-100}
N_ACTION_STEPS=${N_ACTION_STEPS:-100}
WANDB=${WANDB:-offline}          # online | offline | disabled
WANDB_PROJECT=${WANDB_PROJECT:-cutlery-g9}

# Download the dataset at a fixed revision if it is not there yet.
if [ ! -f "${DATASET_ROOT}/meta/info.json" ]; then
  hf download "${DATASET_REPO}" --repo-type dataset --revision "${DATASET_REVISION}" --local-dir "${DATASET_ROOT}"
fi

args=(
  --dataset.repo_id="${DATASET_REPO}"
  --dataset.root="${DATASET_ROOT}"
  --policy.type=act
  --policy.device=cuda
  --policy.chunk_size="${CHUNK_SIZE}"
  --policy.n_action_steps="${N_ACTION_STEPS}"
  --policy.push_to_hub=false
  --batch_size="${BATCH_SIZE}"
  --num_workers="${NUM_WORKERS}"
  --steps="${STEPS}"
  --save_freq="${SAVE_FREQ}"
  --log_freq=200
  --output_dir="outputs/train/${RUN_NAME}"
  --job_name="${RUN_NAME}"
)
[ -n "${EPISODES}" ] && args+=(--dataset.episodes="${EPISODES}")
if [ "${WANDB}" = "disabled" ]; then
  args+=(--wandb.enable=false)
else
  args+=(--wandb.enable=true --wandb.mode="${WANDB}" --wandb.disable_artifact=true --wandb.project="${WANDB_PROJECT}")
fi

mkdir -p outputs/train
lerobot-train "${args[@]}" 2>&1 | tee "outputs/train/${RUN_NAME}.log"
