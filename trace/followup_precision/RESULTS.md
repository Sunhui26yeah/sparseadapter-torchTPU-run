# Result of the follow-up experiment

The plan, written before the runs, is in `PLAN.md`. All 13 new runs completed. With the two seed-42 runs reused from the migration, every group has 5 seeds.

**Primary outcome: no effect detected.** Dev accuracy of `tpu_default` minus `tpu_highest` is -0.20 points on average (95% CI -2.00 to +1.61, n = 5). The interval includes 0, so 5 seeds show no effect; differences of up to about 2 points cannot be excluded.

## Dev accuracy (%)

| Seed | `gpu` | `tpu_highest` | `tpu_default` | default - highest |
|---|---|---|---|---|
| 42 | 87.75 | 86.27 | 87.01 | +0.74 |
| 1 | 87.75 | 87.50 | 87.25 | -0.25 |
| 2 | 87.50 | 87.25 | 88.97 | +1.72 |
| 3 | 86.52 | 86.52 | 85.05 | -1.47 |
| 4 | 84.80 | 88.24 | 86.52 | -1.72 |
| Mean (SD) | 86.86 (1.26) | 87.16 (0.79) | 86.96 (1.41) | -0.20 (1.45) |

## Secondary outcomes

Mean paired difference with its 95% CI:

| Metric | default - highest | default - `gpu` | highest - `gpu` |
|---|---|---|---|
| Accuracy (points) | -0.20 [-2.00, 1.61] | 0.10 [-1.66, 1.85] | 0.29 [-2.00, 2.59] |
| F1 (points) | -0.14 [-1.45, 1.16] | 0.01 [-1.10, 1.12] | 0.15 [-1.40, 1.71] |
| Dev loss | 0.003 [-0.024, 0.030] | -0.008 [-0.045, 0.028] | -0.011 [-0.035, 0.013] |
| Mean training loss | -0.008 [-0.031, 0.014] | -0.007 [-0.018, 0.004] | 0.001 [-0.016, 0.018] |

Every interval includes 0.

Mask agreement by seed:

| Seed | default vs highest | default vs `gpu` | highest vs `gpu` |
|---|---|---|---|
| 42 | 0.9424 | 0.9342 | 0.9510 |
| 1 | 0.9812 | 0.9855 | 0.9804 |
| 2 | 0.9492 | 0.9532 | 0.9564 |
| 3 | 0.9149 | 0.8603 | 0.9102 |
| 4 | 0.9484 | 0.9713 | 0.9510 |

## Notes

- **Migration thresholds on other seeds.** The migration was accepted on seed 42 only. Applying its thresholds to `tpu_highest` vs `gpu` on the new seeds, seed 3 misses mask agreement (0.9102 < 0.95) and seed 4 misses accuracy (3.43 points > 2.0; the TPU is higher). Seeds 1 and 2 meet both. This check was not in the plan.
- **Retries.** Each run first tries offline mode. On the GPU VM the offline try failed for all 4 runs and the online retry succeeded. The failed logs are kept as `run_failed_offline1.log`.
- **Time (not a planned outcome).** Mean training time was 294.0 s for `gpu`, 185.0 s for `tpu_highest` and 137.7 s for `tpu_default`.

`python3 analyze.py` recomputes these numbers (`analysis.txt`) from `runs/`.
