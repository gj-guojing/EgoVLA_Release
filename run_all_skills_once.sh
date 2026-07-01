#!/bin/bash
set -e

source ~/miniconda3/bin/activate vila
cd ~/GitRepo/EgoVLA_Release

TASKS=(
  "Humanoid-Push-Box-v0"
  "Humanoid-Open-Drawer-v0"
  "Humanoid-Close-Drawer-v0"
  "Humanoid-Pour-Balls-v0"
  "Humanoid-Flip-Mug-v0"
  "Humanoid-Open-Laptop-v0"
  "Humanoid-Stack-Can-v0"
  "Humanoid-Unload-Cans-v0"
  "Humanoid-Insert-Cans-v0"
  "Humanoid-Stack-Can-Into-Drawer-v0"
  "Humanoid-Sort-Cans-v0"
  "Humanoid-Insert-And-Unload-Cans-v0"
)

ROOM_IDX=1
TABLE_IDX=2
SMOOTH_WEIGHT=0.2
NUM_EPISODES=1
NUM_TRIALS=1
SAVING_PATH="all_skills_result_log.txt"
SAVE_FRAMES=0
PROJ_TRAJS=1
HAND_SMOOTH_WEIGHT=0.8
VIDEO_SAVING_PATH="all_skills_video_output"
ADDITIONAL_LABEL="run_all"

rm -f $SAVING_PATH

for TASK in "${TASKS[@]}"; do
    echo "======================================"
    echo "Running task: $TASK"
    echo "======================================"
    bash human_plan/ego_bench_eval/fullpretrain_p30_h5_transv2.sh \
        $TASK $ROOM_IDX $TABLE_IDX $SMOOTH_WEIGHT \
        $NUM_EPISODES $NUM_TRIALS $SAVING_PATH $SAVE_FRAMES \
        $PROJ_TRAJS $HAND_SMOOTH_WEIGHT $VIDEO_SAVING_PATH $ADDITIONAL_LABEL
done
