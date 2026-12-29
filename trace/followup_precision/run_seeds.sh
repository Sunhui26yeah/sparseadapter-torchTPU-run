#!/bin/bash
# run_seeds.sh VENV "GROUP:REPODIR ..." "SEEDS" ["SKIP e.g. gpu:42"]
V=$1; GR=$2; SE=$3; SKIP=$4; H=$HOME/sparseadapter; . $H/$V/bin/activate; mkdir -p $H/fu
for s in $SE; do for g in $GR; do n=${g%%:*}; r=$H/${g##*:}
 [[ " $SKIP " == *" $n:$s "* ]] && continue
 O=$H/fu/${n}_s$s; rm -rf $O; mkdir -p $O/ckpt $O/results; cd $r/examples/pytorch/text-classification
 C="python ./run_glue_sparse.py --model_name_or_path roberta-base --task_name mrpc --do_train --do_eval --overwrite_output_dir --per_device_train_batch_size 48 --per_device_eval_batch_size 48 --output_dir $O/ckpt --device_ids 0 --unfreeze_params ef_ --pruner snip --sparsity 0.25 --attn_mode adapter --attn_option sequential --attn_bn 256 --ffn_mode adapter --ffn_option sequential --ffn_adapter_init_option bert --ffn_bn 256 --num_train_epochs 10 --learning_rate 1e-4 --weight_decay 0.1 --metric_for_best_model accuracy --seed $s --logging_steps 10"
 for off in 1 0; do
  export HF_DATASETS_TRUST_REMOTE_CODE=1 PYTHONPATH=$r/src:$r PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false HF_DATASETS_OFFLINE=$off TRANSFORMERS_OFFLINE=$off
  { echo "# group $n seed $s, git $(git rev-parse HEAD), offline=$off"; git diff -- $r/src | grep '^[+-] ' ; echo "$C"; } > $O/command.sh
  a=$(date -u +%FT%TZ); t=$(date +%s); $C > $O/run.log 2>&1; rc=$?; w=$(( $(date +%s)-t ))
  echo "{\"group\":\"$n\",\"seed\":$s,\"start_utc\":\"$a\",\"end_utc\":\"$(date -u +%FT%TZ)\",\"exit_code\":$rc,\"wall_time_s\":$w,\"offline\":$off}" > $O/meta.json
  [ $rc = 0 ] && break; cp $O/run.log $O/run_failed_offline$off.log; done
 cp $O/ckpt/{train_results,eval_results,trainer_state}.json $O/results/ 2>/dev/null; python $H/masks.py $O > $O/masks.txt 2>&1; rm -rf $O/ckpt
 echo "$(date -u +%T) $n seed=$s rc=$rc wall=${w}s off=$off $(grep -h eval_accuracy $O/results/eval_results.json) $(grep '^masks' $O/masks.txt)"
done; done; echo ALL_DONE
