import cv2
import numpy as np
import pyarrow.parquet as pq
import torch
import sys
sys.path.append("/home/guojing/GitRepo/EgoVLA_Release")
from human_plan.dataset_preprocessing.utils.mano_utils import mano_right, mano_forward_reverse

device = 'cuda'

def project_hand_points(hand_points_3d, img_intrinsics):
    rvec = np.zeros((3, 1))
    tvec = np.zeros((3, 1))
    points_2d, _ = cv2.projectPoints(hand_points_3d, rvec, tvec, img_intrinsics, None)
    return points_2d.reshape(-1, 2)

parquet_path = "/mnt/data/guojing/Downloads/egodex_parquet/EgoDex_Image_999_0000.parquet"
table = pq.read_table(parquet_path)
df = table.to_pandas()

idx = 100
row = df.iloc[idx]

cam_intrinsics = np.array(row['cam_intrinsics']).reshape(3, 3)

right_mano = np.array(row['current_right_hand_pose/mano_parameters']).astype(np.float32)
right_trans = np.array(row['current_right_hand_pose/transformed_hand_trans_cam_frame']).astype(np.float32)
right_pose = np.array(row['current_right_hand_pose/transformed_hand_pose_cam_frame']).astype(np.float32)
right_valid = np.array(row['current_right_hand_pose/valid_state'])

if np.sum(right_valid) > 10:
    right_trans_26 = right_trans.reshape(26, 3)
    wrist_trans = right_trans_26[1]
    right_pose_26 = right_pose.reshape(26, 4, 4)
    wrist_rot = right_pose_26[1, :3, :3]
    
    # Raw ARKit (26 joints, but we map to MANO's 21)
    from human_plan.dataset_preprocessing.utils.mano_utils import holoassist_to_mano_joint_mapping
    arkit_3d = right_pose_26[:, :3, 3]
    arkit_3d_mano_order = arkit_3d[holoassist_to_mano_joint_mapping]
    arkit_2d = project_hand_points(arkit_3d_mano_order, cam_intrinsics)

    # MANO Optimized
    mano_params_t = torch.tensor(right_mano).unsqueeze(0).to(device)
    right_kps3d = mano_forward_reverse(mano_right, mano_params_t, is_right=True, apply_axis_transform=False)
    right_kps3d = right_kps3d.detach().cpu().numpy().reshape(-1, 3)
    
    # Apply wrist rotation then translation
    right_kps3d = (wrist_rot @ right_kps3d.T).T + wrist_trans.reshape(1, 3)
    mano_2d = project_hand_points(right_kps3d, cam_intrinsics)
    
    # Calculate difference
    distances = np.linalg.norm(arkit_2d - mano_2d, axis=1)
    print(f"Mean pixel error between MANO and ARKit: {np.mean(distances):.2f} pixels")
    print(f"Max pixel error: {np.max(distances):.2f} pixels")
    
    # Also 3D error
    dist_3d = np.linalg.norm(arkit_3d_mano_order - right_kps3d, axis=1)
    print(f"Mean 3D error: {np.mean(dist_3d)*1000:.2f} mm")
