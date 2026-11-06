#!/bin/bash
set -e

n_node=1
bs=8
accum=2
workers=4

echo "number of nodes:" $n_node
echo "per device batch size:" $bs
echo "gradient accumulation steps:" $accum
echo "dataloader workers:" $workers

# 使用 GPU 1 (空闲 62GB 显存，充裕且无干扰)
export CUDA_VISIBLE_DEVICES=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export WANDB_MODE=disabled

CHECKPOINTS_ROOT=./checkpoints
RUN_NAME=copy_stack_can_finetune_from_ckpt6720
OUTPUT_DIR=$CHECKPOINTS_ROOT/$RUN_NAME
PRETRAINED_MODEL=$CHECKPOINTS_ROOT/ego_vla_checkpoint/ckpt-6720

mkdir -p $OUTPUT_DIR

/mnt/data2/myminiconda/envs/llava/bin/torchrun --nnodes=$n_node --nproc_per_node=1 --master_port=25089 \
    human_plan/vila_train/train_mem.py \
    --deepspeed VILA/scripts/zero3.json \
    --model_name_or_path $PRETRAINED_MODEL \
    --version qwen2 \
    --vision_tower $PRETRAINED_MODEL/vision_tower \
    --data_mixture otv_sim_fixed_set_STACK_CAN_MIX_train \
    --mm_vision_select_feature cls_patch \
    --mm_projector mlp_downsample \
    --tune_vision_tower True \
    --tune_mm_projector True \
    --tune_language_model False \
    --mm_vision_select_layer -2 \
    --mm_use_im_start_end False \
    --mm_use_im_patch_token False \
    --image_aspect_ratio resize \
    --bf16 True \
    --group_by_modality_length False \
    --output_dir $OUTPUT_DIR \
    --max_steps 1500 \
    --num_train_epochs 20 \
    --per_device_train_batch_size $bs \
    --per_device_eval_batch_size 1 \
    --eval_accumulation_steps 1 \
    --gradient_accumulation_steps $accum \
    --eval_data_mixture otv_sim_fixed_set_STACK_CAN_MIX_train_sub50 \
    --evaluation_strategy "no" \
    --save_strategy "steps" \
    --save_steps 250 \
    --save_total_limit 5 \
    --learning_rate 1e-5 \
    --weight_decay 0. \
    --warmup_ratio 0.03 \
    --lr_scheduler_type "cosine" \
    --logging_steps 10 \
    --model_max_length 4096 \
    --gradient_checkpointing True \
    --dataloader_num_workers $workers \
    --lazy_preprocess True \
    --report_to none \
    --run_name $RUN_NAME \
    --future_index 1 \
    --predict_future_step 30 \
    --max_action 1 \
    --min_action 0 \
    --add_his_obs_step 5 \
    --add_his_imgs True \
    --add_his_img_skip 6 \
    --num_action_bins 256 \
    --action_tokenizer uniform \
    --invalid_token_weight 0.1 \
    --mask_input True \
    --add_current_language_description False \
    --traj_decoder_type transformer_split_action_v2 \
    --raw_action_label True \
    --traj_action_output_dim 48 \
    --input_placeholder_diff_index True \
    --ee_loss_coeff 20.0 \
    --hand_loss_coeff 5.0 \
    --hand_loss_dim 6 \
    --ee_2d_loss_coeff 0.0 \
    --ee_rot_loss_coeff 5.0 \
    --hand_kp_loss_coeff 0.0 \
    --next_token_loss_coeff 0.0 \
    --traj_action_output_ee_2d_dim 0 \
    --traj_action_output_ee_dim 6 \
    --traj_action_output_hand_dim 30 \
    --traj_action_output_ee_rot_dim 12 \
    --ee_rot_representation rot6d \
    --correct_transformation True \
    --include_2d_label True \
    --include_rot_label True \
    --use_short_language_label True \
    --no_norm_ee_label True \
    --tf32 True \
    --merge_hand True \
    --use_mano True \
    --sep_proprio True \
    --sep_query_token True \
    --ee_movement_mask_idx 29 \
    --loss_use_l1 True
