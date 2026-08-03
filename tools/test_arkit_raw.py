import cv2
import numpy as np
import pyarrow.parquet as pq

def project_hand_points(hand_points_3d, img, color, img_intrinsics):
    rvec = np.zeros((3, 1))
    tvec = np.zeros((3, 1))
    points_2d, _ = cv2.projectPoints(hand_points_3d, rvec, tvec, img_intrinsics, None)
    for pt in points_2d:
        x, y = int(pt[0][0]), int(pt[0][1])
        if 0 <= x < img.shape[1] and 0 <= y < img.shape[0]:
            cv2.circle(img, (x, y), radius=3, color=color, thickness=-1)
    return img

parquet_path = "/mnt/data/guojing/Downloads/egodex_parquet/EgoDex_Image_999_0000.parquet"
table = pq.read_table(parquet_path)
df = table.to_pandas()

idx = 100
row = df.iloc[idx]

img_bytes = row['rgb_obs']
img = cv2.imdecode(np.frombuffer(img_bytes, np.uint8), cv2.IMREAD_COLOR)
cam_intrinsics = np.array(row['cam_intrinsics']).reshape(3, 3)

right_pose = np.array(row['current_right_hand_pose/transformed_hand_pose_cam_frame']).astype(np.float32).reshape(26, 4, 4)
right_valid = np.array(row['current_right_hand_pose/valid_state'])

if np.sum(right_valid) > 10:
    # Get raw 3D translations
    raw_3d = right_pose[:, :3, 3] # (26, 3)
    img = project_hand_points(raw_3d, img, (255, 0, 0), cam_intrinsics) # Blue for RAW ARKit
    
cv2.imwrite("/home/guojing/.gemini/antigravity-cli/brain/d5e70229-49b3-40c5-b86c-5372bc5d14b6/scratch/raw_arkit_test.jpg", img)
print("Saved raw ARKit projection.")
