import os
import json
import re
import cv2
import torch
import torch.nn as nn
import pyarrow as pa
import pyarrow.parquet as pq
import numpy as np
import sys

sys.path.append("/home/guojing/GitRepo/EgoVLA_Release")
from human_plan.dataset_preprocessing.utils.mano_utils import mano_right, mano_left, MANO_FINGERTIP_VERT_INDICES, mano_joint_mapping

def optimize_mano_batch(target_joints_3d, is_right=True, iterations=300):
    if len(target_joints_3d) == 0:
        return np.zeros((0, 15), dtype=np.float32), np.zeros((0, 3), dtype=np.float32), np.zeros((0, 3), dtype=np.float32)
        
    device = "cuda" if torch.cuda.is_available() else "cpu"
    mano_model = mano_right if is_right else mano_left
    mano_model.to(device)
    
    # target_joints_3d is list of (21, 3) arrays, filter out None or empty
    N = len(target_joints_3d)
    
    target = torch.tensor(np.array(target_joints_3d), dtype=torch.float32, device=device) # N, 21, 3
    
    global_orient = nn.Parameter(torch.zeros(N, 3, device=device))
    hand_pose = nn.Parameter(torch.zeros(N, 15, device=device))
    transl = nn.Parameter(target[:, 0, :].clone())
    
    optimizer = torch.optim.Adam([global_orient, hand_pose, transl], lr=0.05)
    
    for _ in range(iterations):
        optimizer.zero_grad()
        output = mano_model(
            betas=torch.zeros(N, 10, device=device),
            global_orient=global_orient,
            hand_pose=hand_pose,
            transl=transl,
            return_verts=True
        )
        extra_joints = torch.index_select(
            output.vertices, 1,
            torch.tensor(list(MANO_FINGERTIP_VERT_INDICES.values()), dtype=torch.long, device=device)
        )
        joints = torch.cat([output.joints, extra_joints], dim=1)
        joints = joints[:, mano_joint_mapping]
        
        loss_data = torch.nn.functional.mse_loss(joints, target)
        loss_reg = torch.mean(hand_pose ** 2)
        loss = loss_data + 0.01 * loss_reg
        loss.backward()
        optimizer.step()
        
    return hand_pose.detach().cpu().numpy(), transl.detach().cpu().numpy(), global_orient.detach().cpu().numpy()

def extract_instruction(json_path):
    with open(json_path, 'r', encoding='utf-8') as f:
        text = json.dumps(json.load(f))
    matches = re.findall(r'[A-Za-z][A-Za-z0-9\s,\.]{15,}', text)
    for m in matches:
        m = m.strip()
        if "observation" not in m and "Classification" not in m and "sourceFile" not in m and "VideoPoints" not in m and "bodenai" not in m:
            return m
    return "Pick up the coke and place it into the box."

def get_base_dir(json_path):
    with open(json_path, 'r', encoding='utf-8') as f:
        d = json.load(f)
    vid_path = d.get('metadata', {}).get('files', {}).get('observation_images_stereo_left', '')
    match = re.search(r'(2080473357023440897/segments/.*)/videos', vid_path)
    if match:
        return os.path.join("/mnt/data/guojing/Downloads/boden_dataset/raw_data", match.group(1))
    return None

def process_episode(json_path, save_dir, episode_idx):
    print(f"Processing {json_path}...")
    inst = extract_instruction(json_path)
    
    base_dir = get_base_dir(json_path)
    if not base_dir:
        return
        
    video_file = os.path.join(base_dir, "videos", "chunk-000", "observation.images.stereo_left", "episode_000000.mp4")
    parquet_file = os.path.join(base_dir, "data", "chunk-000", "episode_000000.parquet")
    
    if not os.path.exists(video_file) or not os.path.exists(parquet_file):
        return
        
    df_raw = pq.read_table(parquet_file).to_pandas()
    
    cap = cv2.VideoCapture(video_file)
    frames_bytes = []
    target_w, target_h = 384, 384
    
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        h, w = frame.shape[:2]
        aspect_original = w / h
        aspect_target = target_w / target_h
        if aspect_original > aspect_target:
            new_w = int(h * aspect_target)
            crop_x = (w - new_w) // 2
            frame = frame[:, crop_x:crop_x+new_w]
        else:
            new_h = int(w / aspect_target)
            crop_y = (h - new_h) // 2
            frame = frame[crop_y:crop_y+new_h, :]
        frame = cv2.resize(frame, (target_w, target_h))
        _, buffer = cv2.imencode('.jpg', frame)
        frames_bytes.append(buffer.tobytes())
    cap.release()
    
    min_len = min(len(frames_bytes), len(df_raw))
    frames_bytes = frames_bytes[:min_len]
    
    rgb_obs = []
    cam_intrinsics = []
    instruction = []
    
    orig_w, orig_h = 1746, 1310
    # Determine the cropped size from original dimensions
    aspect_target = target_w / target_h
    if orig_w / orig_h > aspect_target:
        crop_w = int(orig_h * aspect_target)
        crop_h = orig_h
        crop_x = (orig_w - crop_w) // 2
        crop_y = 0
    else:
        crop_w = orig_w
        crop_h = int(orig_w / aspect_target)
        crop_x = 0
        crop_y = (orig_h - crop_h) // 2
        
    scale_x = target_w / crop_w
    scale_y = target_h / crop_h
    
    raw_rj = []
    raw_lj = []
    rj_valid_mask = []
    lj_valid_mask = []
    
    for i in range(min_len):
        raw_int = df_raw['observation.state.stereo_left.intrinsics'].iloc[i]
        fx, fy, cx, cy = raw_int[0], raw_int[1], raw_int[2], raw_int[3]
        
        # Adjust principal point (cx, cy) for the crop
        cx = cx - crop_x
        cy = cy - crop_y
        
        # Scale intrinsics to the target size
        K = np.array([[fx * scale_x, 0, cx * scale_x], [0, fy * scale_y, cy * scale_y], [0, 0, 1]], dtype=np.float32)
        rgb_obs.append(frames_bytes[i])
        cam_intrinsics.append(K.flatten().tolist())
        instruction.append(inst)
        
        rj = df_raw['observation.state.right_hand.joints_cam'].iloc[i]
        if rj is not None and len(rj) > 0:
            raw_rj.append(np.array(rj).reshape(21, 3))
            rj_valid_mask.append(1)
        else:
            rj_valid_mask.append(0)
            
        lj = df_raw['observation.state.left_hand.joints_cam'].iloc[i]
        if lj is not None and len(lj) > 0:
            raw_lj.append(np.array(lj).reshape(21, 3))
            lj_valid_mask.append(1)
        else:
            lj_valid_mask.append(0)

    # Batch MANO IK
    print(f"Batch Optimizing MANO (Right: {len(raw_rj)} frames, Left: {len(raw_lj)} frames)...")
    opt_rj, opt_rj_trans, opt_rj_rot = optimize_mano_batch(raw_rj, is_right=True) if len(raw_rj) > 0 else ([], [], [])
    opt_lj, opt_lj_trans, opt_lj_rot = optimize_mano_batch(raw_lj, is_right=False) if len(raw_lj) > 0 else ([], [], [])
    
    right_hand_mano = []
    left_hand_mano = []
    right_hand_trans = []
    left_hand_trans = []
    right_hand_rot = []
    left_hand_rot = []
    
    rj_idx = 0
    lj_idx = 0
    
    for i in range(min_len):
        if rj_valid_mask[i] == 1:
            right_hand_mano.append(opt_rj[rj_idx].tolist())
            right_hand_trans.append(opt_rj_trans[rj_idx].tolist())
            right_hand_rot.append(opt_rj_rot[rj_idx].tolist())
            rj_idx += 1
        else:
            right_hand_mano.append(np.zeros(15, dtype=np.float32).tolist())
            right_hand_trans.append(np.zeros(3, dtype=np.float32).tolist())
            right_hand_rot.append(np.zeros(3, dtype=np.float32).tolist())
            
        if lj_valid_mask[i] == 1:
            left_hand_mano.append(opt_lj[lj_idx].tolist())
            left_hand_trans.append(opt_lj_trans[lj_idx].tolist())
            left_hand_rot.append(opt_lj_rot[lj_idx].tolist())
            lj_idx += 1
        else:
            left_hand_mano.append(np.zeros(15, dtype=np.float32).tolist())
            left_hand_trans.append(np.zeros(3, dtype=np.float32).tolist())
            left_hand_rot.append(np.zeros(3, dtype=np.float32).tolist())

    schema = pa.schema([
        pa.field('rgb_obs', pa.binary()),
        pa.field('instruction', pa.string()),
        pa.field('cam_intrinsics', pa.list_(pa.float32())),
        pa.field('current_left_hand_pose/mano_parameters', pa.list_(pa.float32())),
        pa.field('current_left_hand_pose/transl', pa.list_(pa.float32())),
        pa.field('current_left_hand_pose/global_orient', pa.list_(pa.float32())),
        pa.field('current_left_hand_pose/valid_state', pa.int32()),
        pa.field('current_right_hand_pose/mano_parameters', pa.list_(pa.float32())),
        pa.field('current_right_hand_pose/transl', pa.list_(pa.float32())),
        pa.field('current_right_hand_pose/global_orient', pa.list_(pa.float32())),
        pa.field('current_right_hand_pose/valid_state', pa.int32())
    ])
    
    table = pa.Table.from_arrays([
        pa.array(rgb_obs),
        pa.array(instruction),
        pa.array(cam_intrinsics),
        pa.array(left_hand_mano),
        pa.array(left_hand_trans),
        pa.array(left_hand_rot),
        pa.array(lj_valid_mask, type=pa.int32()),
        pa.array(right_hand_mano),
        pa.array(right_hand_trans),
        pa.array(right_hand_rot),
        pa.array(rj_valid_mask, type=pa.int32())
    ], schema=schema)
    
    out_file = os.path.join(save_dir, f"episode_{episode_idx}.parquet")
    pq.write_table(table, out_file)
    print(f"Saved {out_file}\n")

def main():
    anno_dir = "/mnt/data/guojing/Downloads/boden_dataset/annotation_data/annotation"
    save_dir = "/mnt/data/guojing/Downloads/boden_dataset/egovla_parquet"
    os.makedirs(save_dir, exist_ok=True)
    
    files = sorted([f for f in os.listdir(anno_dir) if f.endswith(".json")])
    for i, f in enumerate(files):
        json_path = os.path.join(anno_dir, f)
        process_episode(json_path, save_dir, i)
    print("ALL DONE!")

if __name__ == "__main__":
    main()
