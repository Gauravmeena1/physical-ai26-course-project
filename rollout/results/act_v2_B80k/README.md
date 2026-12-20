# ACT v2 B80k rollout evaluation

B80k succeeded in **47 of 50 episodes (94.0%)** on seed 42. The Wilson 95% interval was **83.8%–97.9%**. V1 succeeded in 36 of 50 episodes (72.0%) on the same starting conditions. B80k recovered 13 v1 failures and failed on two v1 successes.

The team also reported **50/50 on the leaderboard**. The analysis below uses the two public runs, where we can match starts and inspect trajectories. The leaderboard episode logs were unavailable, so we cannot tell which placements it tested or pool the scores.

## Why B80k improved

**B80k grasped the fork more reliably and set the knife down closer to the table.** The new demonstrations also put many more examples near the public starting positions, even though the gap at the far end of the knife range remained.

The [v1 100k](https://huggingface.co/malocs15/act_cutlery_v1/blob/cbe826a4818a1963311c89499e3d724f7c074acc/config.json) and [B80k](https://huggingface.co/malocs15/act_cutlery_v2b/blob/45086475039746077059f7b6f30a444d97e5d432/checkpoints/080000/config.json) policy configurations are byte-identical. Both use ACT with ResNet-18, front and wrist images, joint state and 100-action chunks. The [training records](../../../training/README.md) show that B kept the 74 v1 demonstrations and added 83, bringing the training set from 106,930 to 234,335 frames. We evaluated different training steps, 100k for v1 and 80k for B.

### Where the 11 extra successes came from

![Matched episodes by zero-based ID, with 34 shared successes, 13 B80k-only successes, 2 v1-only successes and 1 shared failure](analysis/paired_v1_vs_b80k.png)

The [v1 log](../act_v1/final/original_rollout.jsonl) and [B80k log](final/original_rollout.jsonl) match exactly on initial utensil positions, lighting and instruction for all 50 episodes. Both succeeded on 34 starts and both failed on episode 13. Of the 15 starts where outcomes differed, 13 favored B80k and two favored v1 (two-sided exact McNemar test, p = 0.0074).

| Initial knife Y | v1 | B80k | Net gain |
|---|---:|---:|---:|
| Above 3.167 m, beyond both training sets | 8/17 | 16/17 | +8 |
| At or below 3.167 m | 28/33 | 31/33 | +3 |
| All starts | 36/50 | 47/50 | +11 |

The far-knife group explains **eight of the eleven net gains**. A distant knife predicted trouble for v1, but the knife grasp itself often succeeded. On five of those eight recovered starts (6, 10, 17, 22, 43), v1 lifted the knife and then overshot the **fork**. On two others (24, 32) it missed the knife lift. On episode 47 the knife moved out of position after release. B80k succeeded on all eight.

### What changed in the motion

The knife rose more than 10 cm before the first open command in 46/50 v1 episodes and 49/50 B80k episodes. To compare the subsequent motions fairly, the table uses the **45 matched starts where both policies lifted the knife**.

| Trajectory measurement | v1 | B80k |
|---|---:|---:|
| Median absolute Y distance from gripper to fork at second close | 2.45 cm | 0.80 cm |
| Gripper more than 5 cm past the fork in +Y | 8/45 | 0/45 |
| Fork lifted more than 10 cm within 200 steps of second close | 37/45 | 45/45 |
| Median knife height above its resting height at first open | 6.71 cm | 0.13 cm |
| Median knife XY displacement from first open to second close | 1.28 cm | 0.13 cm |

**Fork grasp.** B80k reduced the absolute Y offset on 41 of the 45 paired starts. All eight large v1 overshoots ended in failure, and B80k succeeded on all eight. This is the clearest explanation for the score change.

**Knife placement.** The demonstrations themselves changed. At the first open command, median knife height above rest fell from **6.94 cm in the 74 old demonstrations to 0.49 cm in the 83 new ones**. B80k reproduced that lower placement. In episodes 5, 44 and 47, the knife moved 10.3–18.6 cm after v1 opened the gripper and less than 0.1 cm with B80k. A lower drop plausibly reduced bouncing and sliding. Episode 44 also had a fork overshoot, so these failure counts overlap.

### How better coverage helped despite the gap

Only **2 of 74** v1 demonstrations started with **both** utensils inside their respective [public reset rectangles](../../../eval/cutlery_arrangement_eval.py). All 39 retained round-2 demonstrations did, bringing B to **41 of 157**. The median distance from a public start to its closest demonstration fell from **7.04 to 3.44 cm** across the four coordinates (fork X, fork Y, knife X, knife Y). For fork XY alone it fell from **3.44 to 0.80 cm**.

### Why success rose from 8/17 to 16/17 beyond the training range

The maximum training knife Y stayed at 3.1668 m. The new demonstrations reached only 3.1513 m. On the 17 public starts beyond that shared training maximum, the knife was **0.61–2.85 cm farther away** along Y. This is a small extrapolation in one coordinate, with the same utensils, cameras and table.

**Most of the improvement came after the knife pickup.** V1 already lifted the knife on 14 of these starts. Its largest problem was returning to the fork, which accounted for five of the eight recoveries (62.5%). Two recoveries came from missed knife lifts and one from a displaced knife.

| Measurement on far-knife starts | v1 | B80k |
|---|---:|---:|
| Knife lifted more than 10 cm before first open | 14/17 | 17/17 |
| Median absolute gripper-to-knife Y offset at first close, all 17 starts | 2.48 cm | 2.43 cm |
| Median absolute gripper-to-fork Y offset at second close, 14 starts where both lifted the knife | 4.44 cm | 0.86 cm |

The knife Y offsets changed little, but the **height at closure** changed on all three v1 misses. In episodes 13, 24 and 32, the gripper was 1.55–1.56 cm above the knife at the first close command with v1 and 0.56 cm above it with B80k. Closing lower may have helped B80k tolerate a horizontal offset. It lifted the knife in all three and completed episodes 24 and 32. Episode 13 still failed after the plate shifted.

**The surrounding layouts became more familiar.** For 16 of these 17 starts, the closest combined placement in B's training set came from the new demonstrations. The largest reduction in distance for an individual utensil was at the fork.

| Median distance to the nearest demonstration across these 17 starts | v1 (74 demos) | B (157 demos) |
|---|---:|---:|
| Fork XY | 2.91 cm | 0.81 cm |
| Knife XY | 5.09 cm | 4.09 cm |
| Both utensils, four coordinates | 8.14 cm | 5.25 cm |

ACT receives fresh images and joint state after each 100-action chunk. More examples of similar fork positions may have helped B80k adjust its return to the fork even after an unfamiliar knife reach. Lower knife releases may also have made the scene more predictable for the next grasp. The trajectories show better fork alignment, but they cannot tell us which visual cues the policy used or whether lower releases helped that alignment.

### How much credit goes to mixing old and new data?

Run A trained on the 83 new demonstrations alone. On the separate seed-46 screen, A100k scored 20/24 and B80k scored 23/24. B won four starts that A missed and lost one that A passed. On seed 44, A scored 12/12 and B scored 11/12. These small screens support selecting B80k, but give limited evidence for how much the old demonstrations contributed. Neither screen is included in the seed-42 result.

At the evaluated checkpoints, v1 had seen roughly 15 passes through its training frames and B80k about 5.5 (steps × batch size ÷ training frames). Seeing a wider variety of examples with fewer repeats might have reduced overfitting. Training loss alone cannot establish that, since the losses (0.024 for v1 and 0.030 for B80k) measure fit to different datasets.

The comparison cannot separate the effects of more examples, different placements, lower releases and checkpoint selection. A useful controlled test would compare both runs at the same step, then vary placement coverage and release height independently while holding the demonstration count fixed.

<details>
<summary>Measurement details and limits</summary>

We used frame zero of the [merged dataset](https://huggingface.co/datasets/malocs15/cutlery-v2-all170/tree/a415713c7f427af14851dc55ee888044543d4aaa) and excluded the 13 v1 episodes listed in [the training script](../../../training/run_v2.sh). Public fork XY ranges are 7.00–7.10 and 3.00–3.10 m. Knife XY ranges are 6.90–7.00 and 3.10–3.20 m. Distances are Euclidean. The four-coordinate distance combines both objects and is distinct from the distance a gripper travels.

Motion measures use the archived 60 Hz trajectories. A close is a transition to a negative gripper command and an open is the reverse. Heights are relative to each object's Z at frame 30. Offsets use the end-effector and object positions at the command frame. These commands are proxies for contact timing. The subgroup and trajectory comparisons are exploratory. The official score uses only plate-relative XY and can credit success before the fork is released.

</details>

## Evaluation settings and artifacts

The official evaluator ran headlessly with one environment, a 40-second timeout, both cameras and a 100-action horizon. The evaluator SHA-256 was `2c2ad6fb6992191412cba1bcb79f7595c2c5705fd716261453fa216f7d160664`. The checkout was `0ae86855e9491d0345c5f398ccaef6911ebb64ab`. Camera and trajectory capture logged observations before the action that could trigger auto-reset. All 406 PNGs and the 50 trajectory records passed capture validation.

- [B80k checkpoint](https://huggingface.co/malocs15/act_cutlery_v2b/tree/45086475039746077059f7b6f30a444d97e5d432/checkpoints/080000)
- Weight SHA-256 `8dad929b29f3677a6d851616e1cf1449463d62fafe6ac74dbf0bac1c063883eb`
- [Episode log](final/original_rollout.jsonl), [episode CSV](final/episodes.csv), [summary](final/summary.json) and [score log](final/score.log)

## Representative screenshots

Episode IDs are zero-based. Frames show the last captured observation before termination. The success condition uses utensil XY relative to the plate, which can register while the fork is still held.

| Episode | Outcome | Screenshot and evidence |
|---:|---|---|
| 10 | Success | [Fork within the XY target while held](screenshots/ep10_front_001315_success.png). The knife is down and the evaluator credited the episode. |
| 12 | Knife never lifted | [Timeout with the fork placed](screenshots/ep12_front_002399_knife_not_lifted.png). The knife never rose above its starting height and never entered its target. |
| 39 | Plate displacement | [Timeout with the plate shifted](screenshots/ep39_front_002399_plate_displacement.png). The plate moved 13.4 cm in XY and both utensils ended outside their plate-relative targets. Episode 13 showed the same pattern with a 15.6 cm XY shift. |

## Analysis files

- [Training loss and seed-42 success rate](analysis/comparison.png) · [Checkpoint metrics](analysis/comparison.csv). Only the selected 80k checkpoint received a full 50-episode evaluation.
- [Cumulative success and starting positions](analysis/final_080000.png) · [Per-episode measurements](analysis/final_080000_detail.csv) · [Grouped outcomes](analysis/final_080000_groups.csv). The nearest demonstration distance uses all 157 training starts. The grouped coverage flag checks the two object cells only.
- Top-down trajectories for [episode 0, success](analysis/final_080000_success_1.png) and [episode 12, failed knife lift](analysis/final_080000_success_0.png). Each plot shows the motion in both environment and plate-relative coordinates.

## Store coverage

The [Store comparison](compare/train157/store-compare.log) used the exact 157 training demonstrations (234,335 frames) selected from the pinned [merged dataset](https://huggingface.co/datasets/malocs15/cutlery-v2-all170/tree/a415713c7f427af14851dc55ee888044543d4aaa). All 50 starting conditions fell in covered object-pose and lighting cells and used reference phrases present in the subset. Store reported 47/50 successes inside combined coverage. No episodes fell outside the specified coverage.

The [fork](compare/train157/object_pose__original_rollout__fork.png), [knife](compare/train157/object_pose__original_rollout__knife.png) and [lighting](compare/train157/image_augmentation__original_rollout__rect_light.png) heatmaps come from one comparison using all three specifications. The lighting spec copy used an intensity ceiling of 8000 to match the evaluator.

A covered cell can contain starts at different coordinates. The Store verdict is compatible with the gap above 3.167 m and does not establish that every fork–knife combination appeared in training.
