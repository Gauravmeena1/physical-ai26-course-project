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

Machine: Brev `massedcompute_L40` (1x L40 48 GB, 14 CPUs), $1.07/h. Speed 6.6-6.7 steps/s, GPU-bound
(data loading 0.006 s/step). The run took 4 h 11 min (07:56-12:08 UTC, 14 Dec); with setup, upload and checks
the machine ran about 4 h 50 min, about $5.2. A 200-step test on the same 74 episodes ran first.

Training loss (L1 + KL, logged every 200 steps). No error, warning or NaN in the log; the gradient norm
stays around 1.9 at the end.

| Step | 10k | 20k | 30k | 40k | 50k | 60k | 70k | 80k | 90k | 100k |
|---|---|---|---|---|---|---|---|---|---|---|
| Loss | 0.081 | 0.050 | 0.041 | 0.036 | 0.032 | 0.030 | 0.029 | 0.027 | 0.025 | 0.024 |

![ACT v1 training loss](results/loss_act_v1.png)

Data: [results/loss_act_v1.csv](results/loss_act_v1.csv). W&B run: project `cutlery-g9`, run `swh8vw8l`.

The loss falls fast during the first 10k steps (about 1.5 epochs), then decreases slowly without going back up.
This is the training loss only; rollout decides whether 100k is better than an earlier checkpoint.

Note for the report: with `--dataset.episodes`, LeRobot 0.4.4 keeps the normalization statistics of the whole
dataset, so the mean/std of state and action come from all 87 episodes, not only the 74 trained on. The 13
extra episodes move these statistics very little.

### Checkpoints

Hugging Face: [malocs15/act_cutlery_v1](https://huggingface.co/malocs15/act_cutlery_v1), commit
`cbe826a4818a1963311c89499e3d724f7c074acc`.

- repository root: final checkpoint (step 100k), a `pretrained_model` folder for `rollout.py`;
- `checkpoints/<step>/` for 010000 ... 100000: the intermediate checkpoints.

All files were checked against the training machine (SHA-256), and the downloaded model loads the same way
`rollout.py` loads it.

## Rollout

Use the current `main`: the upstream fix of 13 Dec sets the joint damping to 10 in rollout, which is what
the state machine used while recording our dataset. An older checkout evaluates under different dynamics.

```bash
git pull
hf download malocs15/act_cutlery_v1 --repo-type model --local-dir checkpoints/act_cutlery_v1
python scripts/rollout.py --task=eval/cutlery_arrangement_eval.py --policy_type=lerobot-act \
  --policy_checkpoint_path=checkpoints/act_cutlery_v1 --device=cuda --enable_cameras --eval_rounds=50 --headless
```

For an intermediate checkpoint, use `--policy_checkpoint_path=checkpoints/act_cutlery_v1/checkpoints/050000`.
Keep `--seed` at its default (42) to compare checkpoints on the same episodes.

`--policy_action_horizon` (for example 20 or 50 instead of 100) changes how many actions run open loop
between two inferences and can be tried without retraining.
