import os
import sys
import cv2
import numpy as np
import pandas as pd
import torch
import pyarrow.parquet as pq

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from human_plan.dataset_preprocessing.utils.mano_utils import mano_forward_reverse, mano_left, mano_right

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

def project_hand_points(hand_points_3d, img, color, img_intrinsics):
    rvec = np.zeros((3, 1))
    tvec = np.zeros((3, 1))
    
    hand_points_3d = np.array(hand_points_3d, dtype=np.float32).reshape(-1, 3)
    points_2d, _ = cv2.projectPoints(hand_points_3d, rvec, tvec, img_intrinsics, None)
    
    for pt in points_2d:
        x, y = int(pt[0][0]), int(pt[0][1])
        # Check if point is within image bounds
        if 0 <= x < img.shape[1] and 0 <= y < img.shape[0]:
            cv2.circle(img, (x, y), radius=4, color=color, thickness=-1)
    
    # Draw connections (naive MANO skeleton drawing)
    # MANO joint map (21 joints):
    # 0: wrist
    # Thumb: 13, 14, 15, 16
    # Index: 1, 2, 3, 17
    # Middle: 4, 5, 6, 18
    # Ring: 10, 11, 12, 19
    # Pinky: 7, 8, 9, 20
    # Let's draw lines based on our MANO mapped order:
    # 0 -> 13 -> 14 -> 15 -> 16
    # 0 -> 1 -> 2 -> 3 -> 17
    # 0 -> 4 -> 5 -> 6 -> 18
    # 0 -> 10 -> 11 -> 12 -> 19
    # 0 -> 7 -> 8 -> 9 -> 20
    
    fingers = [
        [0, 13, 14, 15, 16],
        [0, 1, 2, 3, 17],
        [0, 4, 5, 6, 18],
        [0, 10, 11, 12, 19],
        [0, 7, 8, 9, 20]
    ]
    
    for finger in fingers:
        for i in range(len(finger) - 1):
            pt1 = points_2d[finger[i]][0]
            pt2 = points_2d[finger[i+1]][0]
            x1, y1 = int(pt1[0]), int(pt1[1])
            x2, y2 = int(pt2[0]), int(pt2[1])
            
            if 0 <= x1 < img.shape[1] and 0 <= y1 < img.shape[0] and \
               0 <= x2 < img.shape[1] and 0 <= y2 < img.shape[0]:
                cv2.line(img, (x1, y1), (x2, y2), color, 2)
            
    return img

def main():
    parquet_path = "/mnt/data/guojing/Downloads/egodex_parquet/EgoDex_Image_0_0000.parquet"
    print(f"Reading {parquet_path}...")
    
    table = pq.read_table(parquet_path)
    df = table.to_pandas()
    
    print(f"Total rows: {len(df)}")
    
    # Select a few frames to visualize (e.g. frame 50, 100, 150)
    indices_to_viz = [50, 100, 150]
    
    out_dir = "/home/guojing/.gemini/antigravity-cli/brain/d5e70229-49b3-40c5-b86c-5372bc5d14b6/scratch"
    os.makedirs(out_dir, exist_ok=True)
    
    for idx in indices_to_viz:
        row = df.iloc[idx]
        
        # Load RGB
        img_bytes = row['rgb_obs']
        nparr = np.frombuffer(img_bytes, np.uint8)
        img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
        
        # Intrinsics
        cam_intrinsics = np.array(row['cam_intrinsics']).reshape(3, 3)
        
        # Current Left Hand
        left_mano = np.array(row['current_left_hand_pose/mano_parameters']).astype(np.float32)
        left_trans = np.array(row['current_left_hand_pose/transformed_hand_trans_cam_frame']).astype(np.float32)
        left_pose = np.array(row['current_left_hand_pose/transformed_hand_pose_cam_frame']).astype(np.float32)
        left_valid = np.array(row['current_left_hand_pose/valid_state'])
        
        # Current Right Hand
        right_mano = np.array(row['current_right_hand_pose/mano_parameters']).astype(np.float32)
        right_trans = np.array(row['current_right_hand_pose/transformed_hand_trans_cam_frame']).astype(np.float32)
        right_pose = np.array(row['current_right_hand_pose/transformed_hand_pose_cam_frame']).astype(np.float32)
        right_valid = np.array(row['current_right_hand_pose/valid_state'])
        
        # Process Left
        if np.sum(left_valid) > 10:
            left_trans_26 = left_trans.reshape(26, 3)
            wrist_trans = left_trans_26[1] # Index 1 is the wrist
            left_pose_26 = left_pose.reshape(26, 4, 4)
            wrist_rot = left_pose_26[1, :3, :3]
            
            mano_params_t = torch.tensor(left_mano).unsqueeze(0).to(device)
            left_kps3d = mano_forward_reverse(mano_left, mano_params_t, is_right=False, apply_axis_transform=False)
            left_kps3d = left_kps3d.detach().cpu().numpy().reshape(-1, 3)
            
            # Apply wrist rotation then translation
            left_kps3d = (wrist_rot @ left_kps3d.T).T + wrist_trans.reshape(1, 3)
            img = project_hand_points(left_kps3d, img, (0, 0, 255), cam_intrinsics) 
            
        # Process Right
        if np.sum(right_valid) > 10:
            right_trans_26 = right_trans.reshape(26, 3)
            wrist_trans = right_trans_26[1]
            right_pose_26 = right_pose.reshape(26, 4, 4)
            wrist_rot = right_pose_26[1, :3, :3]
            
            mano_params_t = torch.tensor(right_mano).unsqueeze(0).to(device)
            right_kps3d = mano_forward_reverse(mano_right, mano_params_t, is_right=True, apply_axis_transform=False)
            right_kps3d = right_kps3d.detach().cpu().numpy().reshape(-1, 3)
            
            # Apply wrist rotation then translation
            right_kps3d = (wrist_rot @ right_kps3d.T).T + wrist_trans.reshape(1, 3)
            img = project_hand_points(right_kps3d, img, (0, 255, 0), cam_intrinsics) 
            
        out_path = os.path.join(out_dir, f"egodex_viz_frame_{idx}.jpg")
        cv2.imwrite(out_path, img)
        print(f"Saved {out_path}")

if __name__ == "__main__":
    main()
