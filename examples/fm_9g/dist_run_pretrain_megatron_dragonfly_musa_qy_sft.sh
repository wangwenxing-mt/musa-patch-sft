#!/bin/bash

CURRENT_TIME=$(date "+%Y-%m-%d_%H:%M:%S")
echo $CURRENT_TIME
mkdir -p ./output/$CURRENT_TIME

TP_SIZE=8
PP_SIZE=1
WORLD_SIZE=32
MICRO_BATCH_SIZE=8
NUM_MICROBATCHES=2
(( DP_SIZE = $WORLD_SIZE / ($TP_SIZE * $PP_SIZE) ))
echo $DP_SIZE
(( GLOBAL_BATCH_SIZE = $MICRO_BATCH_SIZE * $NUM_MICROBATCHES * $DP_SIZE ))
echo $GLOBAL_BATCH_SIZE

set -u
  WORK_HOME="$PWD"
  PATCH_HOME="$PWD"/../..
  EXPNAME="tp${TP_SIZE}_pp${PP_SIZE}_dp${DP_SIZE}_mbs${MICRO_BATCH_SIZE}_numbs${NUM_MICROBATCHES}_gbs${GLOBAL_BATCH_SIZE}_gpus${WORLD_SIZE}"
  # DATA_PATH="1 /data/red_p/2019 1 /data/red_p/2020"
#  DATA_PATH="1 /data/datasets/red_p/2019 1 /data/datasets/red_p/2020 1 /data/datasets/red_p/2021 1 /data/datasets/red_p/2022"
  #DATA_PATH=${DATA_PATH_ARGS:-$(
  #	seq -f "1.0 /data/dataset/finemath-4plus/en__finemath-4plus__2025082500/train-%05.0f-of-00064" 0 63 | paste -s)}
  #DATA_PATH="0.000416333 /data/qiyuan/bigmodel_sft_data/humaneval_like_qa_250423_dedup_with_unit_test_pass_0shot_2x/humaneval_like_qa_250423_dedup_with_unit_test_pass_0shot_2x.jsonl\
  #  0.234556793 /data/qiyuan/bigmodel_sft_data/mbpp_like_qa_250423_with_unit_test_pass_0shot_2x/mbpp_like_qa_250714_with_unit_test_pass_dedup_merged_from_leetcode_0shot_1x.jsonl \
  #  0.014737733 /data/qiyuan/bigmodel_sft_data/math500_trainset_gen_rm_emoji_1x_new/math500_trainset_gen_rm_emoji_1x_new.jsonl \
  #  0.023592397 /data/qiyuan/bigmodel_sft_data/sft_checked_code/sft_checked_code.jsonl \
  #  0.242214705 /data/qiyuan/bigmodel_sft_data/sft_code/sft_code.jsonl \
  #  0.272299805 /data/qiyuan/bigmodel_sft_data/sft_math/sft_math.jsonl \
  #  0.058842047 /data/qiyuan/bigmodel_sft_data/sft_fries/sft_fries.jsonl \
  #  0.000163213 /data/qiyuan/bigmodel_sft_data/sft_misc_tasks/sft_misc_tasks.jsonl \
  #  0.037414690 /data/qiyuan/bigmodel_sft_data/sft_if/sft_if.jsonl \
  #  0.012056437 /data/qiyuan/bigmodel_sft_data/gsm8k_gen_rm_emoji_1x/gsm8k_gen_rm_emoji_1x.jsonl \
  #  0.103705848 /data/qiyuan/bigmodel_sft_data/ifeval_like/ifeval_like.jsonl"
  #DATA_PATH=/data/qiyuan/sft/bigmodel_sft_data
  HOSTFILE=./hostfile
  LOG_FILE=./output/$CURRENT_TIME/$EXPNAME.log
  TOKENIZED_MODEL=/data/qiyuan/sft/bigmodel
  SCRIPT_FILE=./8B/run_pretrain_dragonfly_musa_qy_sft.sh
  RDZV_ID=$CURRENT_TIME
  VOCAB_FILE=/data/9g_8b_tokenizer/vocab.txt
  DATA_CACHE_PATH=./data_cache/sft_tp${TP_SIZE}_pp${PP_SIZE}_mbs${MICRO_BATCH_SIZE}_gbs${GLOBAL_BATCH_SIZE}
  #DATA_CACHE_PATH=./data_cache/red_p_tp${TP_SIZE}_pp${PP_SIZE}_mbs${MICRO_BATCH_SIZE}_gbs${GLOBAL_BATCH_SIZE}
set +u

cmd="bash -c 'cd $WORK_HOME; \
     bash $SCRIPT_FILE $WORK_HOME $PATCH_HOME $EXPNAME $HOSTFILE \
     $TP_SIZE $PP_SIZE \
     $MICRO_BATCH_SIZE $GLOBAL_BATCH_SIZE $TOKENIZED_MODEL $RDZV_ID $VOCAB_FILE $DATA_CACHE_PATH"

COUNT=0
hostlist=$(grep -v '^#\|^$' $HOSTFILE | awk '{print $1}' | xargs)
hostlen=$(cat $HOSTFILE | wc -l )

COUNT=0
hostlist=$(grep -v '^#\|^$' $HOSTFILE | awk '{print $1}' | xargs)
for host in ${hostlist[@]}; do
  # cmd_ssh=$cmd" > $LOG_FILE.$COUNT.$host 2>&1'"
  cmd_ssh=$cmd" &'"
  # cmd_ssh=$cmd" '"
  echo $cmd_ssh
  ssh -f -n -p 62218 $host $cmd_ssh
  # echo $host, "bash -c 'cd $FlagScale_HOME/megatron; nohup bash $SCRIPT_FILE $PROJ_HOME $EXPNAME $HOSTFILE \"$DATA_PATH\" >> $LOG_FILE.$COUNT.$host 2>&1 &'"
  # ssh -f -n $host "bash -c 'cd $FlagScale_HOME/megatron; nohup bash $SCRIPT_FILE $PROJ_HOME $EXPNAME $HOSTFILE \"$DATA_PATH\" >> $LOG_FILE.$COUNT.$host 2>&1 &'"
  ((COUNT++))
done
