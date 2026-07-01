#!/bin/bash
echo "Starting Seen evaluation (batch_script_30hz_h5.py)"
echo "Logs will be saved to eval_seen_rerun.log"
echo "======================================================"
source ~/miniconda3/bin/activate vila
python human_plan/ego_bench_eval/batch_eval/batch_script_30hz_h5.py > eval_seen_rerun.log 2>&1
echo "Finished Seen evaluation"
