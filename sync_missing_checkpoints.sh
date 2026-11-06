#!/bin/bash
set -e

REMOTE_HOST="8.145.58.117"
REMOTE_PORT="1023"
REMOTE_DIR="/mnt/data2/guojing/GitRepo/EgoVLA_Release/checkpoints/copy_stack_can_finetune_from_ckpt6720"
LOCAL_BASE="/mnt/data/guojing/GitRepo/EgoVLA_Release/checkpoints/copy_stack_can_finetune_from_ckpt6720"

for CKPT in checkpoint-750 checkpoint-1000 checkpoint-1250; do
    LOCAL_DIR="$LOCAL_BASE/$CKPT"
    echo "=========================================================="
    echo "[$(date)] Syncing $CKPT..."
    echo "=========================================================="
    mkdir -p "$LOCAL_DIR"
    
    scp -P $REMOTE_PORT root@$REMOTE_HOST:$REMOTE_DIR/$CKPT/config.json "$LOCAL_DIR/"
    scp -r -P $REMOTE_PORT root@$REMOTE_HOST:$REMOTE_DIR/$CKPT/llm "$LOCAL_DIR/"
    scp -r -P $REMOTE_PORT root@$REMOTE_HOST:$REMOTE_DIR/$CKPT/vision_tower "$LOCAL_DIR/"
    scp -r -P $REMOTE_PORT root@$REMOTE_HOST:$REMOTE_DIR/$CKPT/mm_projector "$LOCAL_DIR/"
    scp -r -P $REMOTE_PORT root@$REMOTE_HOST:$REMOTE_DIR/$CKPT/traj_decoder "$LOCAL_DIR/"
    
    echo "[$(date)] Successfully synced $CKPT!"
done

echo "All missing checkpoints (750, 1000, 1250) synced successfully!"
