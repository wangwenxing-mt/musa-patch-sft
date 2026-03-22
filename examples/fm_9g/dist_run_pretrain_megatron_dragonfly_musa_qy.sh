#!/bin/bash

CURRENT_TIME=$(date "+%Y-%m-%d_%H:%M:%S")
echo $CURRENT_TIME
mkdir -p ./output/$CURRENT_TIME

TP_SIZE=8
PP_SIZE=1
WORLD_SIZE=32
MICRO_BATCH_SIZE=8
NUM_MICROBATCHES=1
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
  DATA_PATH=${DATA_PATH_ARGS:-$(
  	seq -f "1.0 /data/dataset/finemath-4plus/en__finemath-4plus__2025082500/train-%05.0f-of-00064" 0 63 | paste -s)}
  HOSTFILE=./hostfile
  LOG_FILE=./output/$CURRENT_TIME/$EXPNAME.log
  TOKENIZED_MODEL=/data/user/yanhui/share_user_long/qiqi/exps/cpm4_8b/job_48009.iter_3000_llama_format
  SCRIPT_FILE=./8B/run_pretrain_dragonfly_musa_qy.sh
  RDZV_ID=$CURRENT_TIME
  VOCAB_FILE=/data/9g_8b_tokenizer/vocab.txt
  DATA_CACHE_PATH=./data_cache/finemath-4plus_tp${TP_SIZE}_pp${PP_SIZE}_mbs${MICRO_BATCH_SIZE}_gbs${GLOBAL_BATCH_SIZE}
  #DATA_CACHE_PATH=./data_cache/red_p_tp${TP_SIZE}_pp${PP_SIZE}_mbs${MICRO_BATCH_SIZE}_gbs${GLOBAL_BATCH_SIZE}
set +u

cmd="bash -c 'cd $WORK_HOME; \
     bash $SCRIPT_FILE $WORK_HOME $PATCH_HOME $EXPNAME $HOSTFILE \"$DATA_PATH\" \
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
