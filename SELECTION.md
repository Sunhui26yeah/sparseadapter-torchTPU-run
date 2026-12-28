# SLUG: `sparseadapter`

- Paper: He et al., *SparseAdapter: An Easy Approach for Improving the Parameter-Efficiency of Adapters*, Findings of EMNLP 2022, https://arxiv.org/abs/2210.04284
- Code: https://github.com/Shwai-He/SparseAdapter @ `3eadd48826934afe8dd2511184234bfb639b384a`

## Candidates

Run times are estimates made before any run (the paper reports neither training time nor hardware).

| # | Experiment (paper reference) | Model | Dataset | Est. time on v5e-1 | Fits 16 GB | Script in the repository |
|---|---|---|---|---|---|---|
| 1 | **Large-Sparse adapter, r=256, s=75%, MRPC (Table 3)** | RoBERTa-base | GLUE MRPC (3,668 train / 408 dev) | under 1 h | yes | `text-classification/run_glue.sh` (ships with MRPC) |
| 2 | Large-Sparse adapter, r=256, s=75%, CoLA / STS-B / RTE (Table 3) | RoBERTa-base | GLUE | under 1 h each | yes | same script, other task |
| 3 | SNIP, s=40%, r=64, MRPC (Table 1) | RoBERTa-base | GLUE MRPC | under 1 h | yes | same script |
| 4 | SNIP, s=40%, r=256, SQuAD v1.1 (Table 2) | BERT-base | SQuAD (88k train) | several hours | yes | `question-answering/run_qa.sh` |
| 5 | SNIP, s=40%, r=512, XSum (Table 2) | BART-large | XSum (204k train) | days | doubtful at batch 48 | `summarization/run_summarization.sh` |

## Chosen: candidate 1

The paper's headline claim is that the Large-Sparse setting outperforms even full fine-tuning. Table 3 supports it, and on MRPC with RoBERTa-base the r=256, s=75% adapter reaches **89.5** accuracy against 87.4 for the standard adapter and 88.0 for full fine-tuning (Table 1). That is the largest single-task gain over full fine-tuning in the RoBERTa half of Table 3. MRPC is also the task for which the repository ships `run_glue.sh`. The data and the model are public and need no permission. It exercises the method completely: adapter insertion, SNIP scoring with gradients on the masks, global top-k masking, and sparse training.

The GLUE table in the repository README reports different numbers from the paper (a different task set and different values). The paper's tables are the reference here.

## Command

Base: `examples/pytorch/text-classification/run_glue.sh`. Run from `examples/pytorch/text-classification` with `PYTHONPATH=<repo>/src:<repo>`:

```bash
python ./run_glue_sparse.py \
  --model_name_or_path roberta-base --task_name mrpc \
  --do_train --do_eval --overwrite_output_dir \
  --per_device_train_batch_size 48 --per_device_eval_batch_size 48 \
  --output_dir <OUT> --device_ids "0" \
  --unfreeze_params ef_ --pruner snip --sparsity 0.25 \
  --attn_mode adapter --attn_option sequential --attn_bn 256 \
  --ffn_mode adapter --ffn_option sequential --ffn_adapter_init_option bert --ffn_bn 256 \
  --num_train_epochs 10 --learning_rate 1e-4 \
  --weight_decay 0.1 --metric_for_best_model accuracy \
  --seed 42 --logging_steps 10
```

Differences from the shipped `run_glue.sh`, all applied identically on the GPU and the TPU:

| Argument | Shipped | Here | Why |
|---|---|---|---|
| `--pruner` | `rand` | `snip` | The paper's default method for Table 3 |
| `--sparsity` | `1.` | `0.25` | In this code the value is the fraction **kept** (`petl/options.py`: "the non-zero rate in adapters"); `1.` disables pruning. s=75% is 0.25 |
| `--attn_bn`, `--ffn_bn` | 64 | 256 | r=256 (Table 3) |
| `--device_ids` | `0 1 2 3 4 5 6 7` | `0` | One accelerator. The code multiplies the per-device batch by the number of ids, so the global batch is 48 instead of 384. 48 is within the paper's search range (8 to 64); 384 is not |
| `--seed` | 42 (default) | 42 | Made explicit |
| `--logging_steps` | 500 (default) | 10 | Observation only: gives a usable loss curve |

Everything else is the repository's value, including `max_seq_length` 128 (the paper states 512), no warmup (the paper states 10%), AdamW, float32 training, and evaluation once, after the last step. SNIP scoring runs under the code's own float16 `autocast`. Total: 77 steps per epoch, 770 steps.

**Smoke caps:** `--max_steps 60 --save_steps 50`, nothing else. The full run saves a checkpoint at step 500 (the default), so the smoke run also saves one.

## Consistency criteria (committed before the first TPU run)

Reference: one GPU full run of the original code, seed 42. The paper reports single values with no standard deviations or seed counts, so thresholds come from its effect sizes and the size of the evaluation set. Weight initialization, data order and the pruning batches come from the CPU generator and should match; dropout masks come from the device generator and will differ, so losses cannot match exactly.

**Full run: all four must pass**

| Metric | Threshold | Justification |
|---|---|---|
| Dev accuracy | abs. difference <= 2.0 points | Table 3 metric for MRPC. The claimed gain of Large-Sparse over the standard adapter is 2.1 points (89.5 vs. 87.4). A deviation as large as the claim would fail. 2.0 points is 8 of the 408 dev examples; the binomial standard error of one accuracy near 88% is 1.6 points |
| Mean training loss over the run (`train_loss`) | relative difference <= 10% | Checks optimization, not only the end point. It averages 770 steps, so dropout noise is small |
| Fraction of adapter weights kept | abs. difference <= 0.01 | The s=75% of Table 3 defines the method. Absolute kept fraction is compared with the GPU's, not with 0.25, because float16 score underflow can create ties at the threshold |
| Mask agreement (fraction of mask entries equal to the GPU's) | >= 0.95 | SNIP scoring is deterministic given the seed (dropout is off), so the TPU must select essentially the same weights. Two unrelated masks with 25% kept agree on 62.5% |

Dev F1 and eval loss are reported but not used as criteria: F1 is computed from the same predictions as accuracy, and the eval loss after 10 epochs on 3.7k examples is dominated by a few confident errors.

**Smoke run (60 steps): looser check, all must pass**

| Metric | Threshold |
|---|---|
| Exit code 0, checkpoint and eval files written, no `nan` | required |
| Mean training loss | relative difference <= 15% |
| Dev accuracy | abs. difference <= 6.0 points (the model is still leaving the majority-class solution) |
| Fraction kept; mask agreement | <= 0.01; >= 0.95 |

Masks are read from the `down_mask` / `up_mask` buffers in the saved `pytorch_model.bin`.
