# Migration log: SparseAdapter on TPU v5e with TorchTPU

## Machines (checked before first use)

| | TPU VM | GPU VM |
|---|---|---|
| Name, zone | `issta-v5e1`, us-south1-a | `issta-g2`, us-east4-a |
| Hardware | `v5litepod-1` (1x1, one v5e chip) | g2-standard-8, one NVIDIA L4 (24 GB) |
| Image | `v2-alpha-tpuv5-lite` | Deep Learning VM, Ubuntu 22.04, CUDA 12.9 image, driver 580.196.07 |
| Environment | Python 3.11, torch 2.15.0, torch_tpu 0.3.0, tokenizers 0.13.3, datasets 2.21.0, numpy 2.4.6 | Python 3.8, torch 1.13.1+cu117, tokenizers 0.10.1, datasets 2.14.7, numpy 1.23.5 |

`requirements.txt` cannot be installed as written: transformers 4.17.0 needs a newer tokenizers than the pinned 0.10.1. The repository ships its own transformers (4.9.0.dev0) in `src/`, which is what runs, so the PyPI package was left out on both machines.

## Attempts

| Attempt | Type | Commit | PR | Exit | Wall time | Outcome | Issue |
|---|---|---|---|---|---|---|---|
| 0 | setup | c73b2b9 | none | 1 | 53 s | torch 2.16 is incompatible with torch_tpu 0.3.0 | #6 |
| 1 | smoke, original code | 40b2b27 | #8 | 1 | 7 s | `six` missing | #11 |
| 2 | smoke | 801dd13 | #19 | 1 | 7 s | `torch.tpu.is_available()` is internal | #22 |
| 3 | smoke | 2d630df | #23 | 1 | 23 s | `layer_norm` fails under float16 autocast | #25 |
| 4 | smoke | 68b8eb7 | #27 | 0 | 33 s | completed; **silent failure**, mask agreement 0.9415 < 0.95 | #33 |
| 5 | smoke | ece3850 | #34 | 0 | 40 s | passed all smoke checks | none |
| 6 | **full** | 27b1bb6 | #37 | 0 | 203 s | **passed all criteria** | none |

GPU reference runs (original code, commit c73b2b9): smoke 55 s, full 315 s, both exit code 0.

## Decisions and deviations

- The protocol file was one directory above the path given; the copy used is the one whose working directory matches (#1).
- Attempt 0 (a setup failure) happened before the GPU reference runs, because the GPU zone had no capacity at first and the TPU environment was built meanwhile. The first launch on the TPU (attempt 1) came after the GPU smoke run.
- The criteria in `SELECTION.md` were committed before any run and never changed.
- The GPU VM was started a second time (05:28 to 05:31 UTC) to find the cause of attempt 4's failure.
- Agent wait excluded from operation time: 05:14:44 to 05:16:12 UTC (session interrupted by the user). No permission was requested and no dataset was deleted.
- Commits and cost figures follow the protocol's text ("Claude Opus 5.5" and its prices). The session transcript shows the model as `claude-opus-5-6`.

## Final state

- **Final code:** the project code on `main` is that of commit ece3850, run in full at 27b1bb6 (which adds only trace files).
- **Part A holds.** A.1: exit code 0, with metrics and checkpoint written (`trace/attempt-6/`). A.2: same command as on the GPU (`command.sh` of both runs). A.3: all four criteria pass (`trace/attempt-6/meta.json`).
- **First completed on the TPU:** attempt 4.
- **First met the consistency criteria:** attempt 5 (smoke check), attempt 6 (full criteria).
