#!/usr/bin/env bash
# ACT v2: run A, then run B, with the same settings as v1 (training/train_act.sh).
#   run A  act_cutlery_v2a  malocs15/cutlery-v2-new83   all 83 new episodes (39 round-2 + 44 round-4)
#   run B  act_cutlery_v2b  malocs15/cutlery-v2-all170  the 74 good v1 episodes + the 83 new ones = 157
#
# Run from the repository root, after `python training/prepare_v2_data.py`:
#   nohup bash training/run_v2.sh > outputs/train/run_v2.log 2>&1 &
# RUNS="a" or RUNS="b" runs only one of them. Other train_act.sh variables (STEPS, WANDB, ...) pass through.
set -euo pipefail

RUNS=${RUNS:-"a b"}

# v1 episodes kept in v1 (the 13 failed ones, 44 46 53 58 61 64 67 68 70 71 80 81 83, are left out).
# In cutlery-v2-all170 the v1 episodes keep their indices 0-86; round-2 is 87-125, round-4 126-169.
V1_GOOD="0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,17,18,19,20,21,22,23,24,25,26,27,28,29,30,31,32,33,34,35,36,37,38,39,40,41,42,43,45,47,48,49,50,51,52,54,55,56,57,59,60,62,63,65,66,69,72,73,74,75,76,77,78,79,82,84,85,86"
NEW_IN_ALL170=$(seq -s, 87 169)

for run in ${RUNS}; do
  case "${run}" in
    a) DATASET_REPO=malocs15/cutlery-v2-new83 EPISODES="" RUN_NAME=act_cutlery_v2a bash training/train_act.sh ;;
    b) DATASET_REPO=malocs15/cutlery-v2-all170 EPISODES="[${V1_GOOD},${NEW_IN_ALL170}]" RUN_NAME=act_cutlery_v2b bash training/train_act.sh ;;
    *) echo "unknown run '${run}' (use a or b)" >&2; exit 1 ;;
  esac
done
