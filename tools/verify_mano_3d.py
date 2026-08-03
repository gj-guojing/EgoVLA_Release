import pyarrow.parquet as pq
import numpy as np
import torch
import sys
import matplotlib.pyplot as plt

sys.path.append("/home/guojing/GitRepo/EgoVLA_Release")
from human_plan.dataset_preprocessing.utils.mano_utils import mano_right, mano_joint_mapping, MANO_FINGERTIP_VERT_INDICES

def verify_mano_3d():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    mano_right.to(device)
    
    parquet_path = "/mnt/data/guojing/Downloads/boden_dataset/egovla_parquet/episode_0.parquet"
    print(f"Reading {parquet_path}...")
    df = pq.read_table(parquet_path).to_pandas()
    
    # Pick frame 112 which we used before
    frame_idx = 112
    row = df.iloc[frame_idx]
    
    mano_params = np.array(row['current_right_hand_pose/mano_parameters'])
    valid = row['current_right_hand_pose/valid_state']
    
    if valid != 1:
        print("MANO state is invalid for this frame!")
        return
        
    # Forward MANO with neutral wrist (no global orientation or translation)
    global_orient = torch.zeros(1, 3, device=device)
    hand_pose = torch.tensor(mano_params, dtype=torch.float32, device=device).unsqueeze(0)
    transl = torch.zeros(1, 3, device=device)
    
    with torch.no_grad():
        output = mano_right(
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
        
    joints_np = joints[0].cpu().numpy()
    
    # Plotting
    fig = plt.figure(figsize=(8, 8))
    ax = fig.add_subplot(111, projection='3d')
    
    # MANO kinematics tree for drawing lines
    # wrist:0, index:1-4, middle:5-8, pinky:9-12, ring:13-16, thumb:17-20
    fingers = [
        [0, 13, 14, 15, 16], # Thumb
        [0, 1, 2, 3, 17],    # Index
        [0, 4, 5, 6, 18],    # Middle
        [0, 10, 11, 12, 19], # Ring
        [0, 7, 8, 9, 20]     # Pinky
    ]
    
    colors = ['r', 'g', 'b', 'c', 'm']
    
    for i, finger in enumerate(fingers):
        pts = joints_np[finger]
        ax.plot(pts[:, 0], pts[:, 1], pts[:, 2], color=colors[i], linewidth=2, marker='o', markersize=5)
        
    # Set view angle
    ax.view_init(elev=20, azim=45)
    
    ax.set_xlabel('X')
    ax.set_ylabel('Y')
    ax.set_zlabel('Z')
    ax.set_title(f"Pure MANO Pose from Parquet (Frame {frame_idx})")
    
    out_path = "/home/guojing/.gemini/antigravity-cli/brain/d5e70229-49b3-40c5-b86c-5372bc5d14b6/scratch/mano_3d_verification.png"
    plt.savefig(out_path, dpi=150, bbox_inches='tight')
    print(f"Saved 3D plot to {out_path}")

if __name__ == "__main__":
    verify_mano_3d()
