# Follow-up experiment: does the TorchTPU matmul precision default change the final result?

Written and committed before any of these runs. It is separate from the migration (attempts 0 to 6) and changes nothing on `main`'s project code.

**Question.** Without `torch.set_float32_matmul_precision("highest")`, TorchTPU rounds the inputs of float32 matmuls to bfloat16. Does this change the final result of the experiment in `SELECTION.md`?

| Group | Code | Matmul precision |
|---|---|---|
| `gpu` | original code (c73b2b9) | full (CUDA default) |
| `tpu_highest` | final `main` | `highest` |
| `tpu_default` | final `main` with that one line set to `medium` | TorchTPU default |

- **Seeds:** 42, 1, 2, 3, 4 in every group (15 runs). Seed 42 of `gpu` and `tpu_highest` reuses the runs of the migration (`trace/gpu_full`, `trace/attempt-6`).
- **Command:** the full command of `SELECTION.md`; only `--seed` varies.
- **Primary outcome:** dev accuracy of `tpu_default` minus `tpu_highest`, paired by seed: mean difference and its 95% t-interval (n = 5).
- **Secondary outcomes:** dev F1, dev loss, mean training loss, mask agreement between the two TPU groups, and both TPU groups against `gpu`.
- **Reading the result:** an interval that excludes 0 is evidence of an effect. An interval that includes 0 means that no effect was detected with 5 seeds, not that there is none. Every run is reported, including failed ones; no seed is added or dropped after seeing results.
