MASTER_PORT=$((RANDOM % 50001 + 10000))

forget_losses=(
    NPO+KL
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
gradient_accumulation_steps=20
save_root=../autodl-tmp/results
forget_coeff=0.1
regularization_coeff=1.0
save_checkpoint=true
num_epochs=5
split=forget10

CORESET_METHOD=${CORESET_METHOD:-random}
CORESET_PCT=${CORESET_PCT:-50.0}
CORESET_SEED=${CORESET_SEED:-42}
CORESET_INDEX_FILE=${CORESET_INDEX_FILE:-tofu_data/indices/tofu_forget10_${CORESET_METHOD}_${CORESET_PCT}_${CORESET_SEED}.json}

for forget_loss in ${forget_losses[@]}; do
    for lr in ${learning_rates[@]}; do
        for task_id in ${task_list[@]}; do
            BASE_COMMON="use_LoRA=$use_LoRA forget_coeff=$forget_coeff regularization_coeff=$regularization_coeff lr=$lr split=$split forget_loss=$forget_loss num_epochs=$num_epochs \
                mask=$mask fix_ref_model=$fix_ref_model batch_size=$batch_size gradient_accumulation_steps=$gradient_accumulation_steps save_root=$save_root save_checkpoint=$save_checkpoint"

            for step_dir in ../autodl-tmp/results/phi1.5/${split}_task_${task_id}/${forget_loss}/epoch${num_epochs}_lr_${lr}_${lr}_freq_1_5_FixRef${fix_ref_model}_mask${mask}_${forget_coeff}_${regularization_coeff}/True_${CORESET_METHOD}_${CORESET_PCT}/${task_id}/unlearn_times_1/checkpoint-*; do
                step=(22 33 44 55)
                echo "Evaluating coreset checkpoint step: $step"
                CUDA_VISIBLE_DEVICES=0 torchrun --nproc_per_node=1 --master_port=$MASTER_PORT \
                        eval.py \
                        --config-name=phi1-5_tofu.yaml \
                        task_id=$task_id \
                        eval_unlearn_step=$step \
                        use_coreset=true \
                        coreset_method=$CORESET_METHOD \
                        coreset_pct=$CORESET_PCT \
                        coreset_index_file=$CORESET_INDEX_FILE \
                        $BASE_COMMON
            done
        done
    done
done