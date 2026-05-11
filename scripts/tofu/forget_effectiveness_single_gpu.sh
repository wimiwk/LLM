MASTER_PORT=$((RANDOM % 50001 + 10000))

# Alternate baseline setting recommended by the repo owner.
forget_losses=(
    NPO+GD
)

task_list=(1)
export TASK_LIST=$(IFS=,; echo "${task_list[*]}")

learning_rates=(
    1e-5
)

mask=true
use_LoRA=false
fix_ref_model=false
batch_size=1
gradient_accumulation_steps=10
save_root=../autodl-tmp/baseline_alternate
forget_coeff=1.0
regularization_coeff=1.0
save_checkpoint=true
num_epochs=5
save_steps=last
alternate=true
optim_cfg=adam
retain_freq=5
forget_lr=1e-5

# Pure LLM selection is the current default. Override from shell if needed, e.g.
# CORESET_METHOD=embedding_kcenter bash scripts/tofu/forget_effectiveness_single_gpu.sh
# CORESET_METHOD=embedding_llm_rerank bash scripts/tofu/forget_effectiveness_single_gpu.sh
CORESET_METHOD=${CORESET_METHOD:-pure_llm_select}
CORESET_SEED=${CORESET_SEED:-42}
CORESET_DATA_FILE_10=${CORESET_DATA_FILE_10:-null}
CORESET_DATA_FILE_50=${CORESET_DATA_FILE_50:-null}

for forget_loss in ${forget_losses[@]}; do
    for lr in ${learning_rates[@]}; do
        for task_id in ${task_list[@]}; do
            # Shared Hydra overrides for all four experiments.
            BASE_COMMON="use_LoRA=$use_LoRA forget_coeff=$forget_coeff regularization_coeff=$regularization_coeff lr=$lr forget_lr=$forget_lr forget_loss=$forget_loss num_epochs=$num_epochs \
                mask=$mask fix_ref_model=$fix_ref_model batch_size=$batch_size gradient_accumulation_steps=$gradient_accumulation_steps save_root=$save_root save_checkpoint=$save_checkpoint \
                alternate=$alternate optim_cfg=$optim_cfg retain_freq=$retain_freq"

            # 4) forget10 with 50% coreset
            CORESET_PCT=50.0
            if [ "$CORESET_DATA_FILE_50" != "null" ] && [ -n "$CORESET_DATA_FILE_50" ]; then
                RUN_CORESET_METHOD=embedding_llm_fusion
                RUN_CORESET_INDEX_FILE=null
                RUN_CORESET_DATA_FILE=$CORESET_DATA_FILE_50
                if [ ! -f "$RUN_CORESET_DATA_FILE" ]; then
                    echo "Missing coreset data file: $RUN_CORESET_DATA_FILE"
                    echo "Generate it first with create_tofu_coreset.py --method embedding_llm_fusion"
                    exit 1
                fi
            else
                RUN_CORESET_METHOD=$CORESET_METHOD
                RUN_CORESET_INDEX_FILE=tofu_data/indices/tofu_forget10_${CORESET_METHOD}_${CORESET_PCT}_${CORESET_SEED}.json
                RUN_CORESET_DATA_FILE=null
                if [ ! -f "$RUN_CORESET_INDEX_FILE" ]; then
                    echo "Missing coreset index file: $RUN_CORESET_INDEX_FILE"
                    echo "Generate it first with create_tofu_coreset.py --method $CORESET_METHOD"
                    exit 1
                fi
            fi

            CUDA_VISIBLE_DEVICES=0 torchrun --nproc_per_node=1 --master_port=$MASTER_PORT \
                    eval.py \
                    --config-name=phi1-5_tofu.yaml \
                    task_id=$task_id \
                    split=forget10 \
                    eval_unlearn_step=last \
                    use_coreset=true \
                    coreset_method=$RUN_CORESET_METHOD \
                    coreset_pct=$CORESET_PCT \
                    coreset_index_file=$RUN_CORESET_INDEX_FILE \
                    coreset_data_file=$RUN_CORESET_DATA_FILE \
                    $BASE_COMMON
        done
    done
done