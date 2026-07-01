#!/bin/bash
source ~/miniconda3/bin/activate vila
cd /home/guojing/GitRepo/EgoVLA_Release

echo "======================================================"
echo "Starting Unseen evaluation (batch_script_30hz_h5_full.py)"
echo "Logs will be saved to eval_unseen.log"
echo "======================================================"
python human_plan/ego_bench_eval/batch_eval/batch_script_30hz_h5_full.py > eval_unseen.log 2>&1
echo "Unseen evaluation finished with exit code $?."

echo "======================================================"
echo "Starting Seen evaluation (batch_script_30hz_h5.py)"
echo "Logs will be saved to eval_seen.log"
echo "======================================================"
python human_plan/ego_bench_eval/batch_eval/batch_script_30hz_h5.py > eval_seen.log 2>&1
echo "Seen evaluation finished with exit code $?."
