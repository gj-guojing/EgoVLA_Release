import cv2
import numpy as np
import pyarrow.parquet as pq
import torch
import sys
import os

sys.path.append("/home/guojing/GitRepo/EgoVLA_Release")
from human_plan.dataset_preprocessing.utils.mano_utils import mano_right, mano_forward_reverse, holoassist_to_mano_joint_mapping

out_dir = "/home/guojing/.gemini/antigravity-cli/brain/d5e70229-49b3-40c5-b86c-5372bc5d14b6"

def project_hand_points(hand_points_3d, img_intrinsics):
    rvec = np.zeros((3, 1))
    tvec = np.zeros((3, 1))
    points_2d, _ = cv2.projectPoints(hand_points_3d, rvec, tvec, img_intrinsics, None)
    return points_2d.reshape(-1, 2)

parquet_path = "/mnt/data/guojing/Downloads/egodex_parquet/EgoDex_Image_999_0000.parquet"
table = pq.read_table(parquet_path)
df = table.to_pandas()

frames_to_test = [50, 100, 200, 300]
results = []

for idx in frames_to_test:
    row = df.iloc[idx]
    
    img_bytes = row['rgb_obs']
    img = cv2.imdecode(np.frombuffer(img_bytes, np.uint8), cv2.IMREAD_COLOR)
    cam_intrinsics = np.array(row['cam_intrinsics']).reshape(3, 3)

    right_mano = np.array(row['current_right_hand_pose/mano_parameters']).astype(np.float32)
    right_trans = np.array(row['current_right_hand_pose/transformed_hand_trans_cam_frame']).astype(np.float32)
    right_pose = np.array(row['current_right_hand_pose/transformed_hand_pose_cam_frame']).astype(np.float32)
    right_valid = np.array(row['current_right_hand_pose/valid_state'])
    
    if np.sum(right_valid) < 10:
        continue
        
    wrist_trans = right_trans.reshape(26, 3)[1]
    wrist_rot = right_pose.reshape(26, 4, 4)[1, :3, :3]
    arkit_3d = right_pose.reshape(26, 4, 4)[:, :3, 3][holoassist_to_mano_joint_mapping]
    arkit_2d = project_hand_points(arkit_3d, cam_intrinsics)

    # Good MANO
    mano_params_t = torch.tensor(right_mano).unsqueeze(0).to('cuda')
    good_kps3d = mano_forward_reverse(mano_right, mano_params_t, is_right=True, apply_axis_transform=False)
    good_kps3d = good_kps3d.detach().cpu().numpy().reshape(-1, 3)
    good_kps3d = (wrist_rot @ good_kps3d.T).T + wrist_trans.reshape(1, 3)
    good_2d = project_hand_points(good_kps3d, cam_intrinsics)
    
    distances_2d = np.linalg.norm(arkit_2d - good_2d, axis=1)
    mean_err_2d = np.mean(distances_2d)
    
    dist_3d = np.linalg.norm(arkit_3d - good_kps3d, axis=1)
    mean_err_3d = np.mean(dist_3d) * 1000 # mm
    
    results.append({
        "frame": idx,
        "err_2d": mean_err_2d,
        "err_3d": mean_err_3d
    })

    img_overlap = img.copy()
    for pt in arkit_2d:
        cv2.circle(img_overlap, (int(pt[0]), int(pt[1])), 4, (255, 0, 0), -1) # Blue
    for pt in good_2d:
        cv2.circle(img_overlap, (int(pt[0]), int(pt[1])), 2, (0, 255, 0), -1) # Green
    cv2.imwrite(os.path.join(out_dir, f"comparison_overlap_frame_{idx}.jpg"), img_overlap)

print("Images generated.")
for r in results:
    print(f"Frame {r['frame']}: 2D Err = {r['err_2d']:.2f}px, 3D Err = {r['err_3d']:.2f}mm")
