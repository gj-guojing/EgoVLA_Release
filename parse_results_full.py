import re
from collections import defaultdict

def parse_file(filepath):
    success_count = defaultdict(int)
    total_count = defaultdict(int)
    try:
        with open(filepath, "r") as f:
            lines = f.readlines()
            for i in range(0, len(lines)):
                line = lines[i].strip()
                if not line: continue
                
                # Format: Task: Humanoid-Push-Box-v0, Room Idx: 1, Table Idx: 1, ...
                task_match = re.search(r"Task:\s+([A-Za-z0-9\-]+)", line)
                result_match = re.search(r"Result:\s+(True|False)", line)
                
                if task_match and result_match:
                    task = task_match.group(1).replace("Humanoid-", "").replace("-v0", "")
                    result = result_match.group(1) == "True"
                    total_count[task] += 1
                    if result:
                        success_count[task] += 1
    except Exception as e:
        print(f"Error parsing {filepath}: {e}")
    return success_count, total_count

unseen_file = "playground_clean_eval/diverse_eval_aug_transv2_difftableroom_12345_hoi4dhot3dholotaco_right_smooth_retry_0.2_0.8.txt"
seen_file = "playground/eval_result_diverse/transv2_30hz_p30_updated_data_100e_hoi4dhot3dholotaco_6720_fix_smooth_0.2_0.8.txt"

unseen_succ, unseen_tot = parse_file(unseen_file)
seen_succ, seen_tot = parse_file(seen_file)

tasks = [
    "Push-Box", "Open-Drawer", "Close-Drawer", "Open-Laptop", 
    "Pour-Balls", "Flip-Mug", "Unload-Cans", "Insert-Cans", 
    "Stack-Can", "Stack-Can-Into-Drawer", "Sort-Cans", "Insert-And-Unload-Cans"
]

print("| Task | Seen Environment | Unseen Environment | Overall |")
print("|---|---|---|---|")

overall_succ_sum = 0
overall_tot_sum = 0
seen_succ_sum = 0
seen_tot_sum = 0
unseen_succ_sum = 0
unseen_tot_sum = 0

for task in tasks:
    ss = seen_succ.get(task, 0)
    st = seen_tot.get(task, 0)
    seen_rate = f"{ss/st*100:.1f}% ({ss}/{st})" if st > 0 else "N/A"
    
    us = unseen_succ.get(task, 0)
    ut = unseen_tot.get(task, 0)
    unseen_rate = f"{us/ut*100:.1f}% ({us}/{ut})" if ut > 0 else "N/A"
    
    tot_s = ss + us
    tot_t = st + ut
    tot_rate = f"{tot_s/tot_t*100:.1f}% ({tot_s}/{tot_t})" if tot_t > 0 else "N/A"
    
    seen_succ_sum += ss
    seen_tot_sum += st
    unseen_succ_sum += us
    unseen_tot_sum += ut
    overall_succ_sum += tot_s
    overall_tot_sum += tot_t
    
    print(f"| {task} | {seen_rate} | {unseen_rate} | {tot_rate} |")

print("| **Average** | **{:.1f}% ({}/{})** | **{:.1f}% ({}/{})** | **{:.1f}% ({}/{})** |".format(
    (seen_succ_sum/seen_tot_sum*100) if seen_tot_sum else 0, seen_succ_sum, seen_tot_sum,
    (unseen_succ_sum/unseen_tot_sum*100) if unseen_tot_sum else 0, unseen_succ_sum, unseen_tot_sum,
    (overall_succ_sum/overall_tot_sum*100) if overall_tot_sum else 0, overall_succ_sum, overall_tot_sum
))
