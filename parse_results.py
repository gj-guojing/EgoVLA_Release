import re
from collections import defaultdict

with open("playground_clean_eval/diverse_eval_aug_transv2_difftableroom_12345_hoi4dhot3dholotaco_right_smooth_retry_0.2_0.8.txt", "r") as f:
    lines = f.readlines()

success_count = defaultdict(int)
total_count = defaultdict(int)

for i in range(0, len(lines), 2):
    line1 = lines[i].strip()
    if not line1: continue
    # Task: Push-Box, Room Idx: 1, Table Idx: 2, Episode Label: episode_50.hdf5, Trial Label: 0, Result: True
    task_match = re.search(r"Task:\s+([^,]+)", line1)
    result_match = re.search(r"Result:\s+(True|False)", line1)
    
    if task_match and result_match:
        task = task_match.group(1)
        result = result_match.group(1) == "True"
        total_count[task] += 1
        if result:
            success_count[task] += 1

print("Unseen Background Results (Table 1):")
for task in sorted(total_count.keys()):
    sr = success_count[task] / total_count[task] * 100
    print(f"{task}: {sr:.1f}% ({success_count[task]}/{total_count[task]})")
