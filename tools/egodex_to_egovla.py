import os
import h5py
import numpy as np
import torch
import cv2
import sys
import argparse
from tqdm import tqdm

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from human_plan.dataset_preprocessing.utils.mano_utils import obtain_mano_parameters_holoassist, mano_left, mano_right
from human_plan.dataset_preprocessing.utils.hf_dataset import save_data_to_parquet

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# Mapping from EgoDex (ARKit) 21 joints to HoloAssist 26 joints
# We will create a (26, 4, 4) array and place EgoDex joints in the slots that EgoVLA expects
# HoloAssist mapping used in EgoVLA:
# 1: wrist, 2..5: thumb, 7..10: index, 12..15: middle, 17..20: ring, 22..25: pinky

EGODEX_JOINTS_LEFT = [
    'leftHand', # wrist
    # Thumb
    'leftThumbKnuckle', 'leftThumbIntermediateBase', 'leftThumbIntermediateTip', 'leftThumbTip',
    # Index (drop Metacarpal)
    'leftIndexFingerKnuckle', 'leftIndexFingerIntermediateBase', 'leftIndexFingerIntermediateTip', 'leftIndexFingerTip',
    # Middle (drop Metacarpal)
    'leftMiddleFingerKnuckle', 'leftMiddleFingerIntermediateBase', 'leftMiddleFingerIntermediateTip', 'leftMiddleFingerTip',
    # Ring (drop Metacarpal)
    'leftRingFingerKnuckle', 'leftRingFingerIntermediateBase', 'leftRingFingerIntermediateTip', 'leftRingFingerTip',
    # Pinky (drop Metacarpal)
    'leftLittleFingerKnuckle', 'leftLittleFingerIntermediateBase', 'leftLittleFingerIntermediateTip', 'leftLittleFingerTip',
]

EGODEX_JOINTS_RIGHT = [
    'rightHand', # wrist
    # Thumb
    'rightThumbKnuckle', 'rightThumbIntermediateBase', 'rightThumbIntermediateTip', 'rightThumbTip',
    # Index
    'rightIndexFingerKnuckle', 'rightIndexFingerIntermediateBase', 'rightIndexFingerIntermediateTip', 'rightIndexFingerTip',
    # Middle
    'rightMiddleFingerKnuckle', 'rightMiddleFingerIntermediateBase', 'rightMiddleFingerIntermediateTip', 'rightMiddleFingerTip',
    # Ring
    'rightRingFingerKnuckle', 'rightRingFingerIntermediateBase', 'rightRingFingerIntermediateTip', 'rightRingFingerTip',
    # Pinky
    'rightLittleFingerKnuckle', 'rightLittleFingerIntermediateBase', 'rightLittleFingerIntermediateTip', 'rightLittleFingerTip',
]

HOLOASSIST_INDICES = [
    1, 
    2, 3, 4, 5, 
    7, 8, 9, 10, 
    12, 13, 14, 15, 
    17, 18, 19, 20, 
    22, 23, 24, 25
]

def load_egodex_hand_pose(hdf5_file, is_right):
    query_tfs = EGODEX_JOINTS_RIGHT if is_right else EGODEX_JOINTS_LEFT
    
    with h5py.File(hdf5_file, "r") as root:
        N = root['/transforms/camera'].shape[0]
        # (N, 26, 4, 4)
        hand_pose = np.zeros((N, 26, 4, 4), dtype=np.float32)
        # ARKit transforms are in origin frame, same as camera
        for i, tf_name in enumerate(query_tfs):
            if '/transforms/' + tf_name in root:
                hand_pose[:, HOLOASSIST_INDICES[i]] = root['/transforms/' + tf_name][:]
                
        # Confidence
        valid_state = np.zeros((N, 26), dtype=np.float32)
        if 'confidences' in root:
            for i, tf_name in enumerate(query_tfs):
                if '/confidences/' + tf_name in root:
                    conf = root['/confidences/' + tf_name][:]
                    # threshold confidence
                    valid_state[:, HOLOASSIST_INDICES[i]] = (conf > 0.5).astype(np.float32)
        else:
            # if no confidence, assume valid
            valid_state[:, HOLOASSIST_INDICES[i]] = 1.0
            
    # set diagonal to 1 for dummy joints to avoid singular matrix or NaNs
    for j in range(26):
        if j not in HOLOASSIST_INDICES:
            hand_pose[:, j] = np.eye(4)
            valid_state[:, j] = 0.0

    return hand_pose, valid_state

def transform_points_to_current_frame(hand_pose, current_cam_pose):
    # hand_pose: (N, 26, 4, 4)
    # current_cam_pose: (4, 4)
    N, J = hand_pose.shape[:2]
    transformed_pose = np.linalg.inv(current_cam_pose) @ hand_pose
    transformed_trans = transformed_pose[:, :, :3, 3]
    return transformed_trans, transformed_pose

def get_hand_data(hand_dict, current_cam_pose, idx, idx_len=1, frame_skip=1):
    transformed_trans, transformed_pose = transform_points_to_current_frame(
        hand_dict["hand_pose"][idx: idx + idx_len:frame_skip], current_cam_pose
    )
    return {
        "active_flag": hand_dict["active_flag"][idx: idx + idx_len:frame_skip],
        "hand_pose": hand_dict["hand_pose"][idx: idx + idx_len:frame_skip],
        "hand_trans_cam_frame": hand_dict["hand_trans_cam_frame"][idx: idx + idx_len:frame_skip],
        "valid_state": hand_dict["valid_state"][idx: idx + idx_len:frame_skip],
        "track_state": hand_dict["track_state"][idx: idx + idx_len:frame_skip],
        "combined_valid_state": hand_dict["valid_state"][idx: idx + idx_len:frame_skip] * \
            hand_dict["track_state"][idx: idx + idx_len:frame_skip],
        "transformed_hand_trans_cam_frame": transformed_trans,
        "transformed_hand_pose_cam_frame": transformed_pose,
        "mano_parameters": hand_dict["mano_parameters"][idx: idx + idx_len:frame_skip]
    }

def update_dict(src_dict, tgt_dict, prefix):
    for key in tgt_dict.keys():
        src_dict[prefix + "/" + key] = tgt_dict[key]

def process_egodex_episode(hdf5_file, mp4_file, future_len=15, frame_skip=1, image_h=256):
    # Load Video
    cap = cv2.VideoCapture(mp4_file)
    video_fps = cap.get(cv2.CAP_PROP_FPS)
    
    with h5py.File(hdf5_file, "r") as root:
        cam_intrinsics = root['/camera/intrinsic'][:]
        cam_pose = root['/transforms/camera'][:]
        
        if 'llm_type' in root.attrs and root.attrs['llm_type'] == 'reversible':
            direction = root.attrs['which_llm_description']
            lang_instruct = root.attrs['llm_description' if direction == '1' else 'llm_description2'] 
        else:
            lang_instruct = root.attrs['llm_description']
            
    full_len = cam_pose.shape[0]
    
    left_hand_pose, left_valid = load_egodex_hand_pose(hdf5_file, is_right=False)
    right_hand_pose, right_valid = load_egodex_hand_pose(hdf5_file, is_right=True)
    
    hand_infos = {
        "left_hand_pose": {
            "hand_pose": left_hand_pose,
            "valid_state": left_valid,
            "active_flag": np.ones((full_len, 1)),
            "track_state": np.ones((full_len, 26)),
            "hand_trans_cam_frame": np.linalg.inv(cam_pose[:, np.newaxis]) @ left_hand_pose
        },
        "right_hand_pose": {
            "hand_pose": right_hand_pose,
            "valid_state": right_valid,
            "active_flag": np.ones((full_len, 1)),
            "track_state": np.ones((full_len, 26)),
            "hand_trans_cam_frame": np.linalg.inv(cam_pose[:, np.newaxis]) @ right_hand_pose
        }
    }
    
    # Just take translation for hand_trans_cam_frame
    hand_infos["left_hand_pose"]["hand_trans_cam_frame"] = hand_infos["left_hand_pose"]["hand_trans_cam_frame"][:, :, :3, 3]
    hand_infos["right_hand_pose"]["hand_trans_cam_frame"] = hand_infos["right_hand_pose"]["hand_trans_cam_frame"][:, :, :3, 3]
    
    # Run MANO optimization (batch over all frames!)
    print(f"Optimizing MANO for left hand ({full_len} frames)...")
    mano_kps3d_left = obtain_mano_parameters_holoassist(mano_left, hand_infos["left_hand_pose"], is_right=False, apply_axis_transform=False)
    hand_infos["left_hand_pose"]["mano_parameters"] = mano_kps3d_left["optimized_mano_parameters"]
    
    print(f"Optimizing MANO for right hand ({full_len} frames)...")
    mano_kps3d_right = obtain_mano_parameters_holoassist(mano_right, hand_infos["right_hand_pose"], is_right=True, apply_axis_transform=False)
    hand_infos["right_hand_pose"]["mano_parameters"] = mano_kps3d_right["optimized_mano_parameters"]
    
    seq_data = []
    frame_count = -1
    while True:
        ret, frame = cap.read()
        frame_count += 1
        if not ret:
            break
        if frame_count % frame_skip != 0:
            continue
        if frame_count + future_len > full_len:
            break
            
        raw_w = cap.get(cv2.CAP_PROP_FRAME_WIDTH)
        raw_h = cap.get(cv2.CAP_PROP_FRAME_HEIGHT)
        image_w = int(image_h * (raw_w / raw_h))
        
        scale_x = image_w / raw_w
        scale_y = image_h / raw_h
        
        scaled_intrinsics = cam_intrinsics.copy()
        scaled_intrinsics[0, 0] *= scale_x
        scaled_intrinsics[1, 1] *= scale_y
        scaled_intrinsics[0, 2] *= scale_x
        scaled_intrinsics[1, 2] *= scale_y
        
        frame = cv2.resize(frame, (image_w, image_h))
        
        current_data = {
            "seq_name": os.path.basename(hdf5_file),
            "cam_intrinsics": scaled_intrinsics,
            "raw_width": raw_w,
            "raw_height": raw_h,
            "frame_count": frame_count,
            "current_cam_pose": cam_pose[frame_count],
            
            "rgb_obs": frame,
            "language_label": lang_instruct, # Just copy the instruction directly
            
            "current_left_hand_pose": get_hand_data(hand_infos["left_hand_pose"], cam_pose[frame_count], frame_count),
            "current_right_hand_pose": get_hand_data(hand_infos["right_hand_pose"], cam_pose[frame_count], frame_count),
            "future_left_hand_pose": get_hand_data(hand_infos["left_hand_pose"], cam_pose[frame_count], frame_count, future_len),
            "future_right_hand_pose": get_hand_data(hand_infos["right_hand_pose"], cam_pose[frame_count], frame_count, future_len),
        }
        
        if np.sum(current_data["current_left_hand_pose"]["valid_state"]) + \
           np.sum(current_data["current_right_hand_pose"]["valid_state"]) < 13:
            continue
            
        # Flatten structure like EgoVLA parse_single_seq_language does
        flat_data = {
            "seq_name": current_data["seq_name"],
            "cam_intrinsics": current_data["cam_intrinsics"],
            "raw_width": current_data["raw_width"],
            "raw_height": current_data["raw_height"],
            "frame_count": current_data["frame_count"],
            "current_cam_pose": current_data["current_cam_pose"],
            "rgb_obs": current_data["rgb_obs"],
            "language_label": current_data["language_label"]
        }
        update_dict(flat_data, current_data["current_left_hand_pose"], "current_left_hand_pose")
        update_dict(flat_data, current_data["current_right_hand_pose"], "current_right_hand_pose")
        update_dict(flat_data, current_data["future_left_hand_pose"], "future_left_hand_pose")
        update_dict(flat_data, current_data["future_right_hand_pose"], "future_right_hand_pose")
        
        # future 2d points (EgoVLA generates this in parse_single_seq_language usually, we will simulate it)
        # For EgoVLA training, it needs future_left_hand_inframe_mask, future_left_hand_2d, etc.
        # We can implement that too if strictly required by Dataloader.
        seq_data.append(flat_data)
        
    cap.release()
    return seq_data

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_dir", type=str, required=True, help="EgoDex test dir")
    parser.add_argument("--save_dir", type=str, required=True, help="Output parquet dir")
    args = parser.parse_args()
    
    if not os.path.exists(args.save_dir):
        os.makedirs(args.save_dir)
        
    all_seq_data = []
    save_idx = 0
    chunk_id = 0
    
    # Process all tasks
    import glob
    hdf5_files = sorted(glob.glob(os.path.join(args.data_dir, "*", "*.hdf5")))
    
    chunk_size = 50
    for idx, hdf5_file in enumerate(hdf5_files):
        mp4_file = hdf5_file.replace('.hdf5', '.mp4')
        print(f"[{idx+1}/{len(hdf5_files)}] Processing {hdf5_file}...")
        try:
            seq_data = process_egodex_episode(hdf5_file, mp4_file)
            all_seq_data.extend(seq_data)
        except Exception as e:
            print(f"Error processing {hdf5_file}: {e}")
            
        if (idx + 1) % chunk_size == 0 or (idx + 1) == len(hdf5_files):
            print(f"Saving chunk {chunk_id} with {len(all_seq_data)} frames...")
            skip_keys = ["rgb_obs", "language_label", "frame_count", "seq_name", "raw_width", "raw_height"]
            try:
                save_data_to_parquet(all_seq_data, save_idx, args.save_dir, chunk_id, "EgoDex_Image", skip_keys)
                print(f"Chunk {chunk_id} saved successfully!")
                chunk_id += 1
                all_seq_data = [] # Clear memory
            except Exception as e:
                print(f"Failed to save chunk {chunk_id}: {e}")
    
    print("All processing finished!")
