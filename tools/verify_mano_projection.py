import cv2
import pyarrow.parquet as pq
import numpy as np
import torch
import torch.nn as nn
import sys
import os

sys.path.append("/home/guojing/GitRepo/EgoVLA_Release")
from human_plan.dataset_preprocessing.utils.mano_utils import mano_right, MANO_FINGERTIP_VERT_INDICES, mano_joint_mapping

def verify_by_projection():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    mano_right.to(device)
    
    # 1. Load Original Vendor Data for Target Points and Video
    orig_parquet = "/mnt/data/guojing/Downloads/boden_dataset/raw_data/2080473357023440897/segments/sourceFile/2080463093242785793/2080466597562806274_01/data/chunk-000/episode_000000.parquet"
    video_path = "/mnt/data/guojing/Downloads/boden_dataset/raw_data/2080473357023440897/segments/sourceFile/2080463093242785793/2080466597562806274_01/videos/chunk-000/observation.images.stereo_left/episode_000000.mp4"
    
    df_orig = pq.read_table(orig_parquet).to_pandas()
    frame_idx_orig = 112 # Wait, the frames might be offset? No, min_len was used. Frame 112 matches.
    
    joints_3d_orig = df_orig['observation.state.right_hand.joints_cam'].iloc[frame_idx_orig]
    joints_3d_target = np.array(joints_3d_orig).reshape(21, 3)
    target = torch.tensor(joints_3d_target, dtype=torch.float32, device=device).unsqueeze(0)
    
    intrinsics_1d = df_orig['observation.state.stereo_left.intrinsics'].iloc[frame_idx_orig]
    fx, fy, cx, cy = intrinsics_1d[0:4]
    
    # 2. Load Final Generated Parquet Data
    final_parquet = "/mnt/data/guojing/Downloads/boden_dataset/egovla_parquet/episode_0.parquet"
    df_final = pq.read_table(final_parquet).to_pandas()
    
    row_final = df_final.iloc[frame_idx_orig]
    mano_params = np.array(row_final['current_right_hand_pose/mano_parameters'])
    
    # We freeze hand_pose (the 15-dim from final parquet)
    hand_pose = torch.tensor(mano_params, dtype=torch.float32, device=device).unsqueeze(0)
    
    # We only optimize global_orient and transl to "find" the wrist in camera space
    global_orient = nn.Parameter(torch.zeros(1, 3, device=device))
    transl = nn.Parameter(target[:, 0, :].clone())
    
    optimizer = torch.optim.Adam([global_orient, transl], lr=0.05)
    
    print("Aligning the final 15-dim MANO params back to camera space...")
    for _ in range(300):
        optimizer.zero_grad()
        output = mano_right(
            global_orient=global_orient,
            hand_pose=hand_pose, # Frozen!
            transl=transl,
            return_verts=True
        )
        extra_joints = torch.index_select(
            output.vertices, 1,
            torch.tensor(list(MANO_FINGERTIP_VERT_INDICES.values()), dtype=torch.long, device=device)
        )
        joints = torch.cat([output.joints, extra_joints], dim=1)
        joints = joints[:, mano_joint_mapping]
        
        loss = torch.nn.functional.mse_loss(joints, target)
        loss.backward()
        optimizer.step()
        
    print(f"Alignment Loss: {loss.item():.6f}")
    
    opt_joints = joints.detach().cpu().numpy()[0]
    
    # 3. Project to Image
    cap = cv2.VideoCapture(video_path)
    cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx_orig)
    ret, frame = cap.read()
    
    # Project aligned MANO joints (Blue)
    for pt in opt_joints:
        if pt[2] != 0:
            u = (pt[0] / pt[2]) * fx + cx
            v = (pt[1] / pt[2]) * fy + cy
            cv2.circle(frame, (int(u), int(v)), 5, (255, 0, 0), -1) # Blue points

    out_path = "/home/guojing/.gemini/antigravity-cli/brain/d5e70229-49b3-40c5-b86c-5372bc5d14b6/scratch/mano_projection_verification.jpg"
    cv2.imwrite(out_path, frame)
    print(f"Saved projection image to {out_path}")

if __name__ == "__main__":
    verify_by_projection()
