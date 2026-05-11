MASTER_PORT=$((RANDOM % 50001 + 10000))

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
split=forget10
alternate=true
optim_cfg=adam
retain_freq=5
forget_lr=1e-5

CORESET_METHOD=${CORESET_METHOD:-random}
CORESET_PCT=${CORESET_PCT:-10.0}
CORESET_SEED=${CORESET_SEED:-42}
CORESET_INDEX_FILE=${CORESET_INDEX_FILE:-tofu_data/indices/tofu_forget10_${CORESET_METHOD}_${CORESET_PCT}_${CORESET_SEED}.json}

for forget_loss in ${forget_losses[@]}; do
    for lr in ${learning_rates[@]}; do
        for task_id in ${task_list[@]}; do
            BASE_COMMON="use_LoRA=$use_LoRA forget_coeff=$forget_coeff regularization_coeff=$regularization_coeff lr=$lr forget_lr=$forget_lr split=$split forget_loss=$forget_loss num_epochs=$num_epochs \
                mask=$mask fix_ref_model=$fix_ref_model batch_size=$batch_size gradient_accumulation_steps=$gradient_accumulation_steps save_root=$save_root save_checkpoint=$save_checkpoint \
                alternate=$alternate optim_cfg=$optim_cfg retain_freq=$retain_freq"

            CUDA_VISIBLE_DEVICES=0 torchrun --nproc_per_node=1 --master_port=$MASTER_PORT \
                    forget.py \
                    --config-name=phi1-5_tofu.yaml \
                    task_id=$task_id \
                    save_steps=$save_steps \
                    use_coreset=false \
                    coreset_method=full \
                    coreset_pct=100 \
                    coreset_index_file=null \
                    $BASE_COMMON

            CUDA_VISIBLE_DEVICES=0 torchrun --nproc_per_node=1 --master_port=$MASTER_PORT \
                    eval.py \
                    --config-name=phi1-5_tofu.yaml \
                    task_id=$task_id \
                    eval_unlearn_step=last \
                    use_coreset=false \
                    coreset_method=full \
                    coreset_pct=100 \
                    coreset_index_file=null \
                    $BASE_COMMON
        done
    done
done
