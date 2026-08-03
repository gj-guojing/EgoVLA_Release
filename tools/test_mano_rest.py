import cv2
import numpy as np
import torch
import sys
sys.path.append("/home/guojing/GitRepo/EgoVLA_Release")
import pyarrow.parquet as pq

# Redefine smplx mano strictly on cpu
import smplx
mano_right = smplx.create(
  'mano_v1_2/models/MANO_RIGHT.pkl',
  "mano",
  use_pca=True,
  is_rhand=True,
  num_pca_comps=15,
)

betas = torch.zeros(10, dtype=torch.float32).unsqueeze(0)
output = mano_right(
    betas=betas,
    global_orient=torch.zeros(1,3),
    hand_pose=torch.zeros(1,15),
    transl=torch.zeros(1,3),
)
joints = output.joints[0].detach().cpu().numpy()
wrist = joints[0]
middle_mcp = joints[4]  # Wait, is 4 middle MCP? 
print("MANO REST POSE:")
print(f"Wrist: {wrist}")
print(f"Index MCP (Joint 1): {joints[1]}")
print(f"Middle MCP (Joint 4): {joints[4]}")
print(f"Vector Wrist->Middle: {joints[4] - wrist}")
print(f"Vector Wrist->Index: {joints[1] - wrist}")

parquet_path = "/mnt/data/guojing/Downloads/egodex_parquet/EgoDex_Image_999_0000.parquet"
table = pq.read_table(parquet_path)
df = table.to_pandas()
row = df.iloc[100]
right_pose = np.array(row['current_right_hand_pose/transformed_hand_pose_cam_frame']).astype(np.float32).reshape(26, 4, 4)

wrist_pose_cam = right_pose[1]
index_mcp_cam = right_pose[7][:3, 3] # HoloAssist map: 7 is Index
middle_mcp_cam = right_pose[12][:3, 3] # 12 is Middle

middle_mcp_local = np.linalg.inv(wrist_pose_cam) @ np.array([*middle_mcp_cam, 1.0])
index_mcp_local = np.linalg.inv(wrist_pose_cam) @ np.array([*index_mcp_cam, 1.0])
print("\nARKIT POSE (Local wrist frame):")
print(f"Vector Wrist->Middle: {middle_mcp_local[:3]}")
print(f"Vector Wrist->Index: {index_mcp_local[:3]}")

