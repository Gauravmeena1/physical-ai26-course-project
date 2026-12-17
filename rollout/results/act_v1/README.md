# ACT v1 Rollout Evaluation Results

Closed-loop public evaluation of **ACT v1** (`malocs15/act_cutlery_v1` @ revision `cbe826a4818a1963311c89499e3d724f7c074acc`, step `100000`) on `HCIS-CutleryArrangement-SingleArm-v0` using the unmodified [`eval/cutlery_arrangement_eval.py`](../../../eval/cutlery_arrangement_eval.py) (`40 s` timeout, `num_envs=1`, `chunk_size=100`, `n_action_steps=100`, temporal ensembling disabled, headless CUDA with cameras). Audited against the 74-episode training subset of `nirzu97/cutlery-arrange-dataset-final` (`1b549f0`).

## Headline Results

| Stage | Checkpoint | Seed | Success / Total | Success Rate | 95% Wilson CI | Mean Time / Ep |
|---|---|---:|---:|---:|---|---:|
| **Smoke** | `100000` | 45 | 2 / 3 | **66.7%** | `[20.8%, 93.9%]` | 158.4 s |
| **Final Baseline** | `100000` | 42 | **36 / 50** | **72.0%** | **`[58.3%, 82.5%]`** | 137.2 s |

## Key Failure Findings (`14 / 50` Final Failures)

1. **Fork `+Y` grasp overshoot / slip (`8 / 14` failures, including 1 compound):** `6` complete `+Y` air grasps (`+5.9` to `+7.9 cm` overshoot; episodes `06, 10, 17, 22, 43, 49`), `1` partial tip grasp & drop (`34`), plus `1` compound failure (`44`).
2. **Knife first-grasp miss (`4 / 14` failures):** `3` far-`+Y` under-reach + high-Z closures (`13, 24, 32`, all at `knife_y = 3.183–3.195 m`) and `1` tight-spacing (`8.25 cm`) premature high-Z closure (`45`). Across all 50 episodes, success drops from **84.8% (`28/33`)** for `knife_y <= 3.167 m` (74-demo training max) to **47.1% (`8/17`)** for `knife_y > 3.167 m` (two-sided Fisher `p = 0.0079`).
3. **Knife high-drop bounce on release (`3 / 14` failures, including 1 compound):** Releasing the knife from `6.2 cm` above the table caused `10.3–18.6 cm` rebounds out of the right target square (`05, 47`, and `44`).

## Coverage Comparison (`scripts/store.py compare`)

Run the official comparison in the general environment against a store built from the 74 training episodes (note: note in the report whether the store holds 74 or all 87 episodes):

```bash
uv run python scripts/store.py compare \
  --store stores/cutlery-arrange-dataset-final \
  --spec specs/cutlery_arrangement/object_pose.ttl \
  --rollout-log rollout/results/act_v1/final/original_rollout.jsonl
```

## Included Files

### Logs, Summaries & Analysis Plots

- `final/`: `original_rollout.jsonl`, `summary.json`, `episodes.csv`, `score.log` (`seed=42`, `50` episodes)
- `smoke/`: `original_rollout.jsonl`, `summary.json`, `episodes.csv`, `score.log` (`seed=45`, `3` episodes)
- `analysis/comparison.png`, `analysis/comparison.csv` — training loss vs. final `100k` success rate
- `analysis/final_100000.png` — cumulative success curve + fork/knife start scatterplots
- `analysis/final_100000_detail.csv`, `analysis/final_100000_groups.csv` — per-episode metrics, nearest-demo distances, and grouped breakdowns
- `analysis/final_100000_success_0.png` — top-down trajectory of Final Ep `05` (knife high-drop bounce)
- `analysis/final_100000_success_1.png` — top-down trajectory of Final Ep `00` (clean success)

### Curated Smoke Screenshots (`screenshots/`, `seed=45`)

| File | Episode | Step / Time | Role |
|---|---:|---|---|
| `ep02_front_000030_init.png` | 2 | 30 (`0.50 s`) | Initial randomized scene (settled, cool light) |
| `ep02_front_000300_knife_approach.png` | 2 | 300 (`5.00 s`) | Front view: pre-grasp alignment over knife |
| `ep02_wrist_000300_knife_approach.png` | 2 | 300 (`5.00 s`) | Wrist view: fingers centered over knife |
| `ep02_front_000450_knife_lift.png` | 2 | 450 (`7.50 s`) | Knife grasped and lifted (`+23.3 cm` Z) |
| `ep02_front_000600_knife_transport.png` | 2 | 600 (`10.00 s`) | Transporting knife toward right target |
| `ep02_front_000690_knife_released.png` | 2 | 690 (`11.50 s`) | Knife released cleanly beside plate |
| `ep02_front_000960_fork_approach.png` | 2 | 960 (`16.00 s`) | Front view: pre-grasp alignment over fork |
| `ep02_wrist_000960_fork_approach.png` | 2 | 960 (`16.00 s`) | Wrist view: fork occlusion near gripper housing |
| `ep02_front_001110_fork_lift.png` | 2 | 1110 (`18.50 s`) | Fork grasped and lifted (`+20.8 cm` Z) |
| `ep02_front_001200_fork_transport.png` | 2 | 1200 (`20.00 s`) | Transporting fork across plate |
| `ep02_front_001243_success.png` | 2 | 1243 (`20.72 s`) | Final pre-termination frame (success) |
| `ep01_front_001349_success_warm.png` | 1 | 1349 (`22.48 s`) | Final pre-termination frame (warm light success) |
| `ep00_front_000330_fail_air_grasp.png` | 0 | 330 (`5.50 s`) | Front view: tight-spacing air grasp above knife |
| `ep00_wrist_000300_fail_preclose.png` | 0 | 300 (`5.00 s`) | Wrist view: knife + fork distractor before close |
| `ep00_wrist_000330_fail_air_grasp.png` | 0 | 330 (`5.50 s`) | Wrist view: fingers closed on empty air |
| `ep00_front_002399_fail_timeout.png` | 0 | 2399 (`39.98 s`) | Failure timeout (`3.0 cm` plate shift, unmoved utensils) |
