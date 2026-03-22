#!/bin/bash

set -u
  WORK_HOME=$1
  PATCH_HOME=$2
  EXPNAME=$3
  HOSTFILE=$4
  TP_SIZE=$5
  PP_SIZE=$6
  MICRO_BATCH_SIZE=$7
  GLOBAL_BATCH_SIZE=${8}
  TOKENIZED_MODEL=${9}
  RDZV_ID=${10}
  VOCAB_FILE=${11}
  DATA_CACHE_PATH=${12}
set +u
# export ENABLE_PROFILER=1
# export PROFILER_FREQ=4
# export MUSA_LAUNCH_BLOCKING=1
export OMP_NUM_THREADS=4
export MUSA_VISIBLE_DEVICES='0,1,2,3,4,5,6,7'
export MUSA_EXECUTION_TIMEOUT=3000000
export MUSA_KERNEL_TIMEOUT=3200000 
export ACCELERATOR_BACKEND="musa"
export MUSA_BLOCK_SCHEDULE_MODE=1
export MCCL_PROTOS=2
export MCCL_CHECK_POINTERS=0
export CUDA_DEVICE_MAX_CONNECTIONS=1
export MUSA_BLOCK_DISTRIBUTION_GRANULARITY=0
# 增加MCCL 环境变量
export MCCL_IB_QPS_PER_CONNECTION=16
export MCCL_IB_GID_INDEX=3
export MCCL_BUFFSIZE=20480000
export MCCL_IB_TIMEOUT=20
export MCCL_IB_RETRY_CNT=7
export MCCL_CROSS_NIC=1
#export NO_LOSS_REDUCE=1
#export MCCL_SOCKET_IFNAME=bond0
#export GLOO_SOCKET_IFNAME=bond0
#export MCCL_DEBUG=ERROR
#export MCCL_DEBUG_SUBSYS=ALL
export HF_ENDPOINT=https://hf-mirror.com 
#export MUSA_LOG=0x1 # 只打印出错日志，会打印正在收集日志等过程信息

MEGATRON_PATH=/data/qiyuan/Megatron-LM
export PYTHONPATH=${MEGATRON_PATH}:${PATCH_HOME}:$PYTHONPATH
echo $MEGATRON_PATH
if [ ! -d "${MEGATRON_PATH}/build" ]; then
    cd "${MEGATRON_PATH}"
    python setup.py build_ext --inplace
    cd -
fi

CHECKPOINT_PATH=$WORK_HOME/checkpoints/$EXPNAME
mkdir -p $CHECKPOINT_PATH
DATA_PATH=/data/qiyuan/sft/bigmodel_sft_data


LOG_PATH=$WORK_HOME/logs/$EXPNAME
mkdir -p $LOG_PATH
cp $0 $LOG_PATH/
TB_PATH=$WORK_HOME/tboard/$EXPNAME
mkdir -p $TB_PATH
WB_PATH=$WORK_HOME/wandb/$EXPNAME
mkdir -p $WB_PATH
DATA_BLEND=(
    0.000416333 "${DATA_PATH}/humaneval_like_qa_250423_dedup_with_unit_test_pass_0shot_2x/humaneval_like_qa_250423_dedup_with_unit_test_pass_0shot_2x.jsonl"
    0.234556793 "${DATA_PATH}/mbpp_like_qa_250423_with_unit_test_pass_0shot_2x/mbpp_like_qa_250714_with_unit_test_pass_dedup_merged_from_leetcode_0shot_1x.jsonl"
    0.014737733 "${DATA_PATH}/math500_trainset_gen_rm_emoji_1x_new/math500_trainset_gen_rm_emoji_1x_new.jsonl"
    0.023592397 "${DATA_PATH}/sft_checked_code/sft_checked_code.jsonl"
    0.242214705 "${DATA_PATH}/sft_code/sft_code.jsonl" 0.272299805 "${DATA_PATH}/sft_math/sft_math.jsonl" 0.058842047 "${DATA_PATH}/sft_fries/sft_fries.jsonl"
    0.000163213 "${DATA_PATH}/sft_misc_tasks/sft_misc_tasks.jsonl"
    0.037414690 "${DATA_PATH}/sft_if/sft_if.jsonl"
    0.012056437 "${DATA_PATH}/gsm8k_gen_rm_emoji_1x/gsm8k_gen_rm_emoji_1x.jsonl"
    0.103705848 "${DATA_PATH}/ifeval_like/ifeval_like.jsonl"
)


export NODE_ADDR=$(hostname -I | tr ' ' '\n' | grep -E '^10\.18\.(3[12])\.' | head -1)
export GPUS_PER_NODE=8
export NUM_NODES=$(cat $HOSTFILE | wc -l)
export MASTER_ADDR=$(head -n1 $HOSTFILE | awk '{print $1;}')
export NODE_RANK=$(awk '{ranks[$1]=(FNR-1);}END{print ranks["'$NODE_ADDR'"];}' $HOSTFILE)
# export NODE_RANK=$(awk '{ranks[$1]=(FNR-1);}END{print ranks[$NODE_ADDR];}' $HOSTFILE)
export MASTER_PORT=14388

DISTRIBUTED_ARGS=(
    --nproc_per_node $GPUS_PER_NODE 
    --nnodes $NUM_NODES 
    --node_rank $NODE_RANK 
    --master_addr $MASTER_ADDR 
    --master_port $MASTER_PORT 
    --log_dir $WORK_HOME/output_log/$RDZV_ID/$EXPNAME
    --redirects ${LOG_REDIRECTS_LEVEL:-3}
)

MODEL_ARGS=(
    --num-layers 32
    --hidden-size 4096 
    --ffn-hidden-size 14336
    --num-attention-heads 32 
    --kv-channels 128
    --group-query-attention 
    --num-query-groups 8
    --seq-length 4096 
    --max-position-embeddings 8192
    --rotary-base 1000000
    --rotary-percent 1.0
#    --norm-epsilon 1e-6 
    --attention-dropout 0.0 
    --hidden-dropout 0.0 
    --disable-bias-linear 
    --position-embedding-type rope 
#    --no-position-embedding 
    --swiglu 
    --normalization RMSNorm
    --untie-embeddings-and-output-weights
    --attention-backend fused
    # --no-persist-layer-norm
#    --apply-layernorm-1p
)

# 244140625 1T
TRAINING_ARGS=(
#    --seed 42 
    --micro-batch-size $MICRO_BATCH_SIZE 
    --global-batch-size $GLOBAL_BATCH_SIZE  
    # --train-samples 24414062
    --train-iters 1000
#    --lr-decay-iters 1000
    --lr-warmup-iters 0 
    --init-method-std 0.0134
    --use-mcore-models 
#    --no-bias-dropout-fusion
#    --no-bias-swiglu-fusion
    --use-distributed-optimizer
#    --overlap-grad-reduce
#    --overlap-param-gather
    --grad-reduce-in-bf16
    #--cross-entropy-loss-fusion
    #--cross-entropy-fusion-impl te
    --calculate-per-token-loss
    --manual-gc-interval 10
    --empty-unused-memory-level 0
#    --exit-duration-in-mins 235 
    # --use-flash-attn 
    #--sequence-parallel
    --recompute-granularity full
    --recompute-method uniform 
    --recompute-num-layers 1 
    --distributed-backend nccl
    --optimizer-cpu-offload
    --use-precision-aware-optimizer
    --legacy-tokenizer
)

# --no-bias-swiglu-fusion
# --no-rope-fusion
# --no-gradient-accumulation-fusion 
# --transformer-impl local transformer_engine
REGULARIZATION_ARGS=(
    --weight-decay 0.1 
    --adam-beta1 0.9 
    --adam-beta2 0.95 
    --clip-grad 1.0 
)

WARMUP_STEPS=20
WARMUP_SAMPLES=$((WARMUP_STEPS * GLOBAL_BATCH_SIZE))

LEARNING_RATE_ARGS=(
    --lr 1e-4
#    --decoupled-min-lr 4.5e-5
#    --decoupled-lr 5.0e-4 
    --lr-decay-style constant 
    # --lr-warmup-samples ${WARMUP_SAMPLES} 
    --min-lr 1e-4
    # --initial-loss-scale 65536 
    # --min-loss-scale 1.0 
)

MODEL_PARALLEL_ARGS=(
	--tensor-model-parallel-size $TP_SIZE  
	--pipeline-model-parallel-size $PP_SIZE
	# --context-parallel-size 1
	--sequence-parallel
    # --decoder-last-pipeline-num-layers 14
)

MIXED_PRECISION_ARGS=(
    --bf16
    # --attention-softmax-in-fp32 
    # --no-masked-softmax-fusion 
    # --accumulate-allreduce-grads-in-fp32
)

DATA_ARGS=(
    --data-path ${DATA_BLEND[@]}
    --data-cache-path $DATA_CACHE_PATH
    --tokenizer-type SFTTokenizer
    --tokenizer-model ${TOKENIZED_MODEL}
    --split '98,2,0'
    --vocab-size 128256
    --num-workers 1
    --no-create-attention-mask-in-dataloader
    --no-mmap-bin-files
)


EVAL_AND_LOGGING_ARGS=(
    --log-interval 1
    --log-throughput
    --save-interval 500 
    --eval-interval 10000 
    --save $CHECKPOINT_PATH 
    --load "/data/qiyuan/bigmodel-megatron-qy"
    --eval-iters 32
    --tensorboard-dir $TB_PATH 
    --ckpt-format torch_dist
    --no-save-optim
    #--no-save-rng
    --distributed-timeout-minutes 60
    --finetune
    --sft
    --sft-tokenizer-prompt-format bigmodel
#    --no-load-rng
#    --no-load-optim
#    --ckpt-convert-format torch
#    --ckpt-convert-save $WORK_HOME/checkpoints/torch/$EXPNAME
)

TRANSFORMER_ENGINE_ARGS=(
    --transformer-impl transformer_engine
#    --fp8-format e4m3
#    --fp8-recipe mxfp8
#    --fp8-param-gather
#    --fp8-amax-history-len 1024
#    --fp8-amax-compute-algo max
)

# if [ -n "${WANDB_API_KEY}" ]; then
#     EVAL_AND_LOGGING_ARGS+=(
#         --wandb-project ${WANDB_PROJECT:-"Mixtral-Finetuning"}
#         --wandb-exp-name ${WANDB_NAME:-"Mixtral_8x7B"} 
#     )
# fi

cmd="torchrun ${DISTRIBUTED_ARGS[@]} $WORK_HOME/pretrain_fm_9g_sft.py \
        ${MODEL_ARGS[@]} \
        ${TRAINING_ARGS[@]} \
        ${REGULARIZATION_ARGS[@]}
        ${LEARNING_RATE_ARGS[@]} \
        ${MODEL_PARALLEL_ARGS[@]} \
        ${MIXED_PRECISION_ARGS[@]}
        ${DATA_ARGS[@]} \
        ${EVAL_AND_LOGGING_ARGS[@]} \
        ${TRANSFORMER_ENGINE_ARGS[@]}
    "
echo $cmd
eval $cmd
