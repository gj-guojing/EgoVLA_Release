#!/bin/bash
set -e

export PYTHONPATH=/home/guojing/GitRepo/EgoVLA_Release:/home/guojing/GitRepo/Ego_Humanoid_Manipulation_Benchmark/source/extensions/humanoid.tasks:$PYTHONPATH
PYTHON=/home/guojing/miniconda3/envs/vila/bin/python

TASK="Humanoid-Copy-Stack-Can-v0"
ROOM_IDX=1
TABLE_IDX=1
SMOOTH_WEIGHT=0.2
HAND_SMOOTH_WEIGHT=0.8
NUM_EPISODES=10
NUM_TRIALS=1

echo "=========================================================="
echo " Starting Pure Evaluation 1: checkpoint-1500 (10 episodes)"
echo "=========================================================="

CKPT1500="checkpoints/copy_stack_can_finetune_from_ckpt6720/checkpoint-1500"
RES1500="./results_copy_stack_can_pure_checkpoint-1500_10eval.txt"
LABEL1500="copy_stack_can_pure_checkpoint-1500_10eval"
rm -f $RES1500

$PYTHON human_plan/ego_bench_eval/debug_ik_agent.py \
    --model_name_or_path $CKPT1500 \
    --version qwen2 \
    --vision_tower google/siglip-so400m-patch14-384 \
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
    --output_dir logs/pure_eval_1500_temp \
    --num_train_epochs 20 \
    --per_device_train_batch_size 8 \
    --per_device_eval_batch_size 1 \
    --eval_accumulation_steps 1 \
    --gradient_accumulation_steps 1 \
    --eval_data_mixture otv_sim_fixed_set_STACK_CAN_MIX_train_sub50 \
    --evaluation_strategy "no" \
    --save_strategy "steps" \
    --save_steps 250 \
    --save_total_limit 2 \
    --learning_rate 1e-5 \
    --weight_decay 0. \
    --warmup_ratio 0.03 \
    --lr_scheduler_type "constant" \
    --logging_steps 1 \
    --model_max_length 4096 \
    --gradient_checkpointing True \
    --dataloader_num_workers 4 \
    --lazy_preprocess True \
    --report_to none \
    --run_name pure_eval_1500 \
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
    --loss_use_l1 True \
    --task $TASK \
    --room_idx $ROOM_IDX \
    --table_idx $TABLE_IDX \
    --smooth_weight $SMOOTH_WEIGHT \
    --num_episodes $NUM_EPISODES \
    --num_trials $NUM_TRIALS \
    --result_saving_path $RES1500 \
    --save_frames 0 \
    --project_trajs 1 \
    --hand_smooth_weight $HAND_SMOOTH_WEIGHT \
    --video_saving_path "./video_output" \
    --additional_label $LABEL1500 \
    --enable_cameras \
    --headless

echo "=========================================================="
echo " Pure Evaluation 1 (checkpoint-1500) Finished!"
echo " Starting Pure Evaluation 2: ckpt-6720 (10 episodes)"
echo "=========================================================="

CKPT6720="checkpoints/ego_vla_checkpoint/ckpt-6720"
RES6720="./results_copy_stack_can_pure_ckpt-6720_10eval.txt"
LABEL6720="copy_stack_can_pure_ckpt-6720_10eval"
rm -f $RES6720

$PYTHON human_plan/ego_bench_eval/debug_ik_agent.py \
    --model_name_or_path $CKPT6720 \
    --version qwen2 \
    --vision_tower google/siglip-so400m-patch14-384 \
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
    --output_dir logs/pure_eval_6720_temp \
    --num_train_epochs 20 \
    --per_device_train_batch_size 8 \
    --per_device_eval_batch_size 1 \
    --eval_accumulation_steps 1 \
    --gradient_accumulation_steps 1 \
    --eval_data_mixture otv_sim_fixed_set_STACK_CAN_MIX_train_sub50 \
    --evaluation_strategy "no" \
    --save_strategy "steps" \
    --save_steps 250 \
    --save_total_limit 2 \
    --learning_rate 1e-5 \
    --weight_decay 0. \
    --warmup_ratio 0.03 \
    --lr_scheduler_type "constant" \
    --logging_steps 1 \
    --model_max_length 4096 \
    --gradient_checkpointing True \
    --dataloader_num_workers 4 \
    --lazy_preprocess True \
    --report_to none \
    --run_name pure_eval_6720 \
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
    --loss_use_l1 True \
    --task $TASK \
    --room_idx $ROOM_IDX \
    --table_idx $TABLE_IDX \
    --smooth_weight $SMOOTH_WEIGHT \
    --num_episodes $NUM_EPISODES \
    --num_trials $NUM_TRIALS \
    --result_saving_path $RES6720 \
    --save_frames 0 \
    --project_trajs 1 \
    --hand_smooth_weight $HAND_SMOOTH_WEIGHT \
    --video_saving_path "./video_output" \
    --additional_label $LABEL6720 \
    --enable_cameras \
    --headless

echo "=========================================================="
echo " All Pure Evaluations Finished Successfully!"
echo "=========================================================="
