#!/bin/bash
set -e

export PYTHONPATH=$PYTHONPATH:.
PYTHON=/home/guojing/miniconda3/envs/vila/bin/python

mkdir -p data/EgoVLA_SIM_StackCan
rm -rf data/EgoVLA_SIM_StackCan/Stack-Can
ln -s /mnt/data/guojing/GitRepo/EgoVLA_Release/data/custom_stack_can_dataset data/EgoVLA_SIM_StackCan/Stack-Can

DATASET_ROOT=data/EgoVLA_SIM_StackCan
SAVE_PATH=data/processed_data_otv_stack_can
additional_tag=STACK_CAN_MIX

mkdir -p $SAVE_PATH

echo "=== Step 1: Generate Image Parquets ==="
CHUNKS=16
for IDX in {0..15}; do
    $PYTHON human_plan/dataset_preprocessing/otv_isaaclab/generate_img_parquets.py \
        --num_chunk $CHUNKS --clip_starting 0 \
        --chunk_id $IDX --frame_skip 1 \
        --dataset_root $DATASET_ROOT \
        --save_path $SAVE_PATH &
done
wait

echo "=== Step 2: Parquet to Dataset Images ==="
$PYTHON human_plan/dataset_preprocessing/otv_isaaclab/parquet_to_dataset_images.py --save_path $SAVE_PATH

echo "=== Step 3: Generate Images Mapping ==="
$PYTHON human_plan/dataset_preprocessing/otv_isaaclab/generate_images_mapping.py --save_path $SAVE_PATH

echo "=== Step 4: Generate Hand Parquets ==="
CHUNKS=16
for IDX in {0..15}; do
    $PYTHON human_plan/dataset_preprocessing/otv_isaaclab/hf_dataset_fixed_set/generate_hand_parquets.py \
        --num_chunk $CHUNKS --additional_tag $additional_tag \
        --clip_starting 0 \
        --chunk_id $IDX --frame_skip 1 --sample_skip 1 --future_len 61 \
        --dataset_root $DATASET_ROOT \
        --save_path $SAVE_PATH &
done
wait

echo "=== Step 5: Parquet to Dataset Hand ==="
$PYTHON human_plan/dataset_preprocessing/otv_isaaclab/parquet_to_dataset_hand.py --additional_tag $additional_tag --save_path $SAVE_PATH

echo "=== Data Preprocessing Complete for Stack-Can! ==="
