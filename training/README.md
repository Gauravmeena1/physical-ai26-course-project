# Training (ACT)

How we train the policy for Cutlery Arrangement. Owner: Malo.

## Run it

In the general environment, from the repository root:

```bash
make install-gen
source .venv/bin/activate
hf auth login        # write token, needed to download the dataset and upload checkpoints
wandb login          # only if WANDB=online, or to sync an offline run later
bash training/train_act.sh
```

Quick test of the pipeline (a few minutes, nothing logged), for example on Nirzari's 5-episode dataset:

```bash
DATASET_REPO=nirzu97/cutlery-test DATASET_REVISION=main EPISODES="" \
STEPS=200 RUN_NAME=act_smoke WANDB=disabled bash training/train_act.sh
```

All settings are environment variables at the top of [train_act.sh](train_act.sh).

## ACT v1

| Setting | Value | Why |
|---|---|---|
| Dataset | `nirzu97/cutlery-arrange-dataset-final` @ `1b549f0` | final state-machine dataset |
| Episodes | 74 of 87 (106 930 frames, 60 fps) | the 13 episodes marked failed in the visualizer are left out |
| Policy | ACT (LeRobot 0.4.4 defaults: ResNet-18 backbone, 52 M parameters) | course recommendation, fits on one GPU |
| `chunk_size` / `n_action_steps` | 100 / 100 | value of `docs/lerobot_training.md`; 100 actions = 1.7 s at 60 fps |
| Batch size | 16 | |
| Steps | 100 000, checkpoint every 10 000 | LeRobot default; about 15 epochs; intermediate checkpoints let rollout check convergence |
| Learning rate | 1e-5 (LeRobot ACT default) | |
| W&B | offline during training, synced afterwards | |

Machine: Brev `massedcompute_L40` (1x L40 48 GB, 14 CPUs), $1.07/h. Speed about 6.7 steps/s, GPU-bound
(data loading 0.006 s/step), so 100k steps take about 4 h 10 min (about $4.5).

Training loss (L1 + KL):

| Step | 5k | 10k | 20k | 30k | 40k | 50k | 60k |
|---|---|---|---|---|---|---|---|
| Loss | 0.182 | 0.081 | 0.050 | 0.041 | 0.036 | 0.032 | 0.030 |

The checkpoints will be uploaded to the Hugging Face Hub at `malocs15/act_cutlery_v1`.

## Rollout

Use the current `main`: the upstream fix of 13 Dec sets the joint damping to 10 in rollout, which is what
the state machine used while recording our dataset. An older checkout evaluates under different dynamics.

```bash
python scripts/rollout.py --task=eval/cutlery_arrangement_eval.py --policy_type=lerobot-act \
  --policy_checkpoint_path=<path>/pretrained_model --device=cuda --enable_cameras --eval_rounds=50 --headless
```

`--policy_action_horizon` (for example 20 or 50 instead of 100) changes how many actions run open loop
between two inferences and can be tried without retraining.
