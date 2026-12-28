# SparseAdapter on TPU v5e with TorchTPU: report

**The migration succeeded.** The full experiment completes on one TPU v5e chip and meets all four consistency criteria, which were fixed before any run. It took 7 attempts (0 to 6), five of which failed. One of those five failed without any error message.

## Experiment

RoBERTa-base with a Large-Sparse adapter (bottleneck 256, 75% of adapter weights pruned by SNIP) on GLUE MRPC: 10 epochs, 770 steps, batch 48, seed 42. This is the RoBERTa/MRPC cell of Table 3 in the paper. `SELECTION.md` gives the choice, the command and its differences from the shipped script.

## Result

| Metric | TPU (attempt 6) | GPU (original code) | Difference | Threshold | Pass |
|---|---|---|---|---|---|
| Dev accuracy | 86.27% | 87.75% | -1.47 points | <= 2.0 points | yes |
| Mean training loss | 0.3643 | 0.3594 | +1.4% | <= 10% | yes |
| Fraction of adapter weights kept | 0.2500 | 0.2500 | 0.0000 | <= 0.01 | yes |
| Mask agreement with the GPU | 0.9510 | 1 | -0.0490 | >= 0.95 | yes |
| Dev F1 | 90.14% | 91.17% | -1.03 points | reported only | |
| Dev loss | 0.3319 | 0.3175 | +0.0144 | reported only | |

**Why these thresholds.** 2.0 points is just under the 2.1-point gain that the paper claims for this cell (89.5 against 87.4). The loss check covers the whole optimization. The two mask checks verify the method itself: SNIP is deterministic given the seed, so both devices should prune nearly the same weights.

**How to read it**

- The accuracy difference is 6 of 408 examples, from one seed per device. Dropout masks differ between devices, so an exact match is not expected.
- Mask agreement passes by a small margin. Weights and pruning batches are bit-identical on both devices. The GPU's own float16 mask agrees with a float32 computation on only 0.9393, so the remaining difference is consistent with float16 rounding.
- Both runs are below the paper's 89.5 (GPU 87.7, TPU 86.3). The shipped script differs from the paper's text (sequence length 128 instead of 512, no warmup), and the paper does not report the values it selected for each task. This report supports TPU-GPU consistency, not a reproduction of the paper's number.

`curves.pdf` shows both training-loss curves. The original configuration evaluates only once, after the last step, so the evaluation panel has one point per device instead of a curve.

## Attempts

| Attempt | Outcome | Issue | PR |
|---|---|---|---|
| 0 (setup) | torch 2.16 is incompatible with torch_tpu 0.3.0 | #6 | none |
| 1 (smoke, original code) | `six` missing | #11 | #8 |
| 2 (smoke) | device check used an internal TorchTPU function | #22 | #19 |
| 3 (smoke) | `layer_norm` fails under float16 autocast | #25 | #23 |
| 4 (smoke) | completed, but the mask check failed (0.9415) | #33 | #27 |
| 5 (smoke) | passed | none | #34 |
| 6 (full) | passed | none | #37 |

## Code changes

Three original files modified, 85 lines added, 8 deleted, no new code files (`final_vs_original.diff`).

| Commit | Change | Trigger |
|---|---|---|
| 792eb3c | Use the `tpu` device instead of a hard-coded `cuda:0` | `Torch not compiled with CUDA enabled` (#17) |
| b50fe16 | Pass-through wrapper instead of `nn.DataParallel` | no `_scatter` outside CUDA builds (#13) |
| 1fef8a7 | Float16 autocast on the active device | CUDA autocast silently disables itself (#14) |
| 801dd13 | Pruning threshold (`kthvalue`) computed on the CPU | operator missing on the TPU (#12) |
| 2d630df | Detect the TPU through `torch.accelerator` | `is_available is internal to TorchTPU` (#20) |
| 68b8eb7 | `layer_norm` and `softmax` in float32 inside autocast, as on CUDA | mixed-dtype compile error (#24) |
| 51f870a | `set_float32_matmul_precision("highest")` | silent: mask check failed (#33) |
| ece3850 | Float16 results computed in float32 and rounded once, as on CUDA | silent: mask check failed (#33) |

**The most important finding is silent.** TorchTPU's default matmul precision feeds bfloat16 inputs to float32 matmuls, with a relative error of 2.5e-3 instead of about 3e-7. Attempt 4 completed with the GPU's accuracy and nearly the same loss; only the mask check exposed it. With full precision, float32 pruning on the TPU matches the CPU on 99.98% of the weights, up from 94.17%.

## Errors

27 distinct errors and warnings, 39 occurrences. All issues are closed.

| Category | Distinct | Occurrences |
|---|---|---|
| Own scripts and tools (`cause-tooling`) | 7 | 7 |
| Infrastructure (`cause-infra`) | 5 | 5 |
| Device (`cause-device`) | 5 | 7 |
| Environment (`cause-env`) | 4 | 4 |
| Portability (`cause-portability`) | 2 | 11 |
| Numerics (`cause-numerics`) | 2 | 3 |
| Unsupported operator (`cause-unsupported-op`) | 1 | 1 |
| Other (`cause-other`) | 1 | 1 |

- **By host (distinct):** TPU VM 18, local 6, GPU VM 3.
- **By phase (distinct):** selection and setup 6, migration 21, reporting 0.
- **Fixed in code:** E9, E10, E11, E14, E16, E18.
- **Fixed in the environment:** E5, E6, E7, E12, E27.
- **Succeeded on retry or after a corrected command:** E1 to E4, E13, E17, E19, E21, E22.
- **Ignored, with the reason in the issue:** E8, E15, E20, E23, E24, E25, E26.
- **Outside any attempt:** E1 to E4, E6, E9 to E12, E14, E22 to E25.
- **Still open:** none.

## Time and cost

| | Hours | Cost |
|---|---|---|
| TPU VM (start to stop) | 0.56 | $0.68 |
| GPU VM (two sessions) | 0.34 | $0.29 |

| Phase | API calls | Input | Cache write | Cache read | Output | Cost | Agent operation time |
|---|---|---|---|---|---|---|---|
| Selection and setup (before attempt 0) | 14 | 34 | 187,959 | 833,265 | 36,859 | $2.41 | 8.4 min |
| Migration (attempts 0 to 6) | 27 | 58 | 168,177 | 4,692,799 | 67,789 | $3.64 | 16.7 min |
| Reporting (partial) | 2 | 4 | 6,062 | 519,665 | 6,236 | $0.28 | 2.1 min |
| **Total** | 43 | 96 | 362,198 | 6,045,729 | 110,884 | **$6.32** | **27.2 min** |

- The count stops when the transcript was copied (05:43:38 UTC), so writing this report and the final push are not included.
- Costs use the protocol's Claude Opus 5.5 prices. The session transcript shows the model as `claude-opus-5-6`, so the real cost may differ.
- Operation time excludes every training run, as the protocol requires. The agent kept working on the TPU during the GPU full run; counting that time gives 32.2 min.
