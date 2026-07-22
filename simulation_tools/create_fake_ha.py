import os
import json
import numpy as np
import pickle
import cv2

base_dir = "data/ha_dataset/HoloAssist"
seq_name = "seq1"

os.makedirs(f"{base_dir}/raw_data/{seq_name}/Export_py/Video", exist_ok=True)
os.makedirs(f"{base_dir}/raw_data/{seq_name}/Hands", exist_ok=True)
os.makedirs(f"{base_dir}/raw_data/{seq_name}/Video", exist_ok=True)

# 1. Annotation
annotations = [{
    "video_name": "seq1",
    "events": [
        {"start": 0.0, "end": 2.0, "label": "Fine grained action", "attributes": {"Verb": "grab", "Adjective": "none", "Noun": "cup", "adverbial": "none"}}
    ]
}]
with open(f"{base_dir}/data-annotation-trainval-v1_1.json", "w") as f:
    json.dump(annotations, f)

# 2. train list
with open(f"{base_dir}/train-v1_2.txt", "w") as f:
    f.write("seq1\n")
with open(f"{base_dir}/val-v1_2.txt", "w") as f:
    f.write("seq1\n")

# 3. image mapping
os.makedirs("data/ha_dataset", exist_ok=True)
mapping = {"seq1": list(range(100))}
with open("data/ha_dataset/hf_images_v2_mapping.pkl", "wb") as f:
    pickle.dump(mapping, f)

# 4. Dummy video
video_path = f"{base_dir}/raw_data/{seq_name}/Export_py/Video_pitchshift.mp4"
fourcc = cv2.VideoWriter_fourcc(*'mp4v')
out = cv2.VideoWriter(video_path, fourcc, 30.0, (640, 480))
for i in range(30):
    out.write(np.zeros((480, 640, 3), dtype=np.uint8))
out.release()

# 5. Dummy intrinsics
intrinsics = np.eye(3).flatten()
with open(f"{base_dir}/raw_data/{seq_name}/Export_py/Video/Intrinsics.txt", "w") as f:
    data = list(intrinsics) + [640, 480]
    f.write("\t".join(map(str, data)))

# 6. Dummy Pose_sync.txt (n, 18)
pose = np.zeros((30, 18))
for i in range(30):
    pose[i, 2:18] = np.eye(4).flatten()
np.savetxt(f"{base_dir}/raw_data/{seq_name}/Video/Pose_sync.txt", pose)

# 7. Dummy Hands
# (n, 471)
left_hand = np.zeros((30, 471))
right_hand = np.zeros((30, 471))
for i in range(30):
    left_hand[i, 2] = 1 # active
    right_hand[i, 2] = 1 # active
    
    left_hand[i, 0] = i / 30.0
    right_hand[i, 0] = i / 30.0
    
    # joint poses: index 3 to 3+26*16
    for j in range(26):
        left_hand[i, 3 + j*16 : 3 + j*16 + 16] = np.eye(4).flatten()
        right_hand[i, 3 + j*16 : 3 + j*16 + 16] = np.eye(4).flatten()
    
    # valid mask: 3+26*16 to 3+26*16+26
    valid_start = 3 + 26*16
    left_hand[i, valid_start : valid_start+26] = 1
    right_hand[i, valid_start : valid_start+26] = 1

np.savetxt(f"{base_dir}/raw_data/{seq_name}/Hands/Left_sync.txt", left_hand)
np.savetxt(f"{base_dir}/raw_data/{seq_name}/Hands/Right_sync.txt", right_hand)

print("Fake dataset generated.")
