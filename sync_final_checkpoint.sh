#!/bin/bash
set -e

REMOTE_HOST="8.145.58.117"
REMOTE_PORT="1023"
REMOTE_DIR="/mnt/data2/guojing/GitRepo/EgoVLA_Release/checkpoints/copy_stack_can_finetune_from_ckpt6720"
LOCAL_DIR="/mnt/data/guojing/GitRepo/EgoVLA_Release/checkpoints/copy_stack_can_finetune_from_ckpt6720/checkpoint-1500"

mkdir -p $LOCAL_DIR
echo "[$(date)] Syncing checkpoint-1500 (model weights only, skipping optimizer states)..."

scp -P $REMOTE_PORT root@$REMOTE_HOST:$REMOTE_DIR/checkpoint-1500/config.json $LOCAL_DIR/
scp -r -P $REMOTE_PORT root@$REMOTE_HOST:$REMOTE_DIR/checkpoint-1500/llm $LOCAL_DIR/
scp -r -P $REMOTE_PORT root@$REMOTE_HOST:$REMOTE_DIR/checkpoint-1500/vision_tower $LOCAL_DIR/
scp -r -P $REMOTE_PORT root@$REMOTE_HOST:$REMOTE_DIR/checkpoint-1500/mm_projector $LOCAL_DIR/
scp -r -P $REMOTE_PORT root@$REMOTE_HOST:$REMOTE_DIR/checkpoint-1500/traj_decoder $LOCAL_DIR/

echo "[$(date)] Successfully synced checkpoint-1500 to $LOCAL_DIR!"
