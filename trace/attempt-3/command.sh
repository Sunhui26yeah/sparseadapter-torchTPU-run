# cwd: /home/huisun/sparseadapter/repo/examples/pytorch/text-classification
# git: 2d630dfad10fa4a8e315ed58254fbafe7eba2604
export PYTHONPATH=/home/huisun/sparseadapter/repo/src:/home/huisun/sparseadapter/repo PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false
export HF_DATASETS_TRUST_REMOTE_CODE=1
python ./run_glue_sparse.py --model_name_or_path roberta-base --task_name mrpc --do_train --do_eval --overwrite_output_dir --per_device_train_batch_size 48 --per_device_eval_batch_size 48 --output_dir /home/huisun/sparseadapter/runs/attempt-3/ckpt --device_ids 0 --unfreeze_params ef_ --pruner snip --sparsity 0.25 --attn_mode adapter --attn_option sequential --attn_bn 256 --ffn_mode adapter --ffn_option sequential --ffn_adapter_init_option bert --ffn_bn 256 --num_train_epochs 10 --learning_rate 1e-4 --weight_decay 0.1 --metric_for_best_model accuracy --seed 42 --logging_steps 10 --max_steps 60 --save_steps 50
