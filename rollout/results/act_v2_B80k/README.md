# ACT v2 B80k rollout evaluation

B80k succeeded in **47 of 50 episodes (94.0%)** on seed 42. The Wilson 95% interval was **83.8%–97.9%**. V1 succeeded in 36 of 50 episodes (72.0%) on the same starting conditions. B80k recovered 13 v1 failures and failed on two v1 successes.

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

## Store coverage

The course Store compared the final log against all 170 episodes in the pinned [merged dataset](https://huggingface.co/datasets/malocs15/cutlery-v2-all170/tree/a415713c7f427af14851dc55ee888044543d4aaa). All 50 starting conditions fell in covered object-pose and lighting cells and used reference phrases present in the dataset. Store reported 47/50 successes inside combined coverage. No episodes fell outside the specified coverage.

The lighting spec copy used an intensity ceiling of 8000 to match the evaluator. The full published dataset includes 13 episodes excluded during Run B training. The coverage result therefore describes the published dataset.
