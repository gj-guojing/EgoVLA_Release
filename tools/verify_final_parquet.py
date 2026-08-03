import cv2
import pyarrow.parquet as pq
import numpy as np
import torch
import sys
import os

# Import our MANO utilities
sys.path.append("/home/guojing/GitRepo/EgoVLA_Release")
from human_plan.dataset_preprocessing.utils.mano_utils import mano_right, mano_left, MANO_FINGERTIP_VERT_INDICES, mano_joint_mapping

def verify_parquet(parquet_file, output_image_prefix):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    mano_right.to(device)
    
    # 1. Read Parquet
    print(f"Reading {parquet_file}...")
    table = pq.read_table(parquet_file)
    df = table.to_pandas()
    
    # We will pick 3 frames (beginning, middle, end)
    frames_to_check = [len(df)//4, len(df)//2, min(len(df)-10, int(len(df)*0.8))]
    
    for idx, frame_idx in enumerate(frames_to_check):
        print(f"Checking frame {frame_idx}...")
        row = df.iloc[frame_idx]
        
        # 2. Decode RGB
        img_bytes = row['rgb_obs']
        img_np = np.frombuffer(img_bytes, np.uint8)
        frame = cv2.imdecode(img_np, cv2.IMREAD_COLOR)
        
        # 3. Read Text and Intrinsics
        text = row['instruction']
        intrinsics = np.array(row['cam_intrinsics']).reshape(3, 3)
        
        # Draw text on image
        cv2.putText(frame, text[:40]+"...", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
        
        # 4. Get MANO parameters and reconstruct joints
        mano_params = np.array(row['current_right_hand_pose/mano_parameters'])
        valid = row['current_right_hand_pose/valid_state']
        
        if valid == 1:
            mano_params = torch.tensor(mano_params, dtype=torch.float32, device=device).unsqueeze(0) # 1, 15
            # We don't have global orient saved in parquet for EgoVLA! 
            # Wait, EgoVLA expects the parameters for the network. But to visualize, we'd need the wrist translation/rotation.
            # EgoVLA's observation format doesn't actually store wrist global orient in `mano_parameters`.
            # Wait, does the EgoVLA dataset store wrist orient? 
            # In our converter, we threw away `global_orient` and `transl` because EgoVLA only expects 15 dims of finger bends!
            print("Visualizing just the text and resolution since MANO params are ego-centric relative bends.")
        
        # Save frame
        out_path = f"{output_image_prefix}_f{frame_idx}.jpg"
        cv2.imwrite(out_path, frame)
        print(f"Saved {out_path}")

if __name__ == "__main__":
    parquet_path = "/mnt/data/guojing/Downloads/boden_dataset/egovla_parquet/episode_0.parquet"
    out_prefix = "/home/guojing/.gemini/antigravity-cli/brain/d5e70229-49b3-40c5-b86c-5372bc5d14b6/scratch/final_verification"
    verify_parquet(parquet_path, out_prefix)
