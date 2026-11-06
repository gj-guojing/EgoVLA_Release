from llava.data.dataset import LazyVLAHFAbsDataset
import torch
import numpy as np
from typing import Dict, Sequence


OTV_SIM_IMAGE_WIDTH = 1280
OTV_SIM_IMAGE_HEIGHT = 720


# mano_per_dim_min = [
#   -1,
#   1.5,
#   -2,
#   -3,
#   -1.5,
#   -1
# ]
# mano_per_dim_min = torch.concat([
#   torch.Tensor(mano_per_dim_min),
#   -4 * torch.ones(9),
# ])
# mano_per_dim_max = [
#   2.2,
#   3.5,
#   1,
#   0.5,
#   4,
#   5
# ]
# mano_per_dim_max = torch.concat([
#   torch.Tensor(mano_per_dim_max),
#   4 * torch.ones(9),
# ])
# mano_range = mano_per_dim_max - mano_per_dim_min

# def norm_hand_dof(hand_dof):
#   return (hand_dof - mano_per_dim_min) / mano_range

from llava.data.utils import norm_hand_dof


class LazyVLAOTVSimHFAbsDataset(LazyVLAHFAbsDataset):
  def __init__(self, **kwargs):
    super().__init__(**kwargs)


  def init_dataset_specific_info(self):
    self.frame_count_scaler_up = 1
    self.frame_count_scaler = 1
    self.reverse_channel_order = False

    self.raw_image_width = OTV_SIM_IMAGE_WIDTH
    self.raw_image_height = OTV_SIM_IMAGE_HEIGHT


  def get_current_hand_data(self, sample, hand) -> Sequence[torch.Tensor]:
    valid_mask = torch.ones((1, 1))

    trans_key = "current_" + hand + "_mano_trans"
    if trans_key not in sample and "current_" + hand + "_hand_pose/transl" in sample:
      trans_key = "current_" + hand + "_hand_pose/transl"
    if trans_key in sample and len(sample[trans_key]) > 0:
      single_ee_3d = torch.tensor(sample[trans_key]).reshape(-1, 3)
    else:
      single_ee_3d = torch.zeros((1, 3))

    ee_2d_key = "current_" + hand + "_mano_ee_2d"
    if ee_2d_key in sample and len(sample[ee_2d_key]) > 0:
      single_ee_2d = torch.tensor(sample[ee_2d_key]).reshape(-1, 2)
    else:
      single_ee_2d = torch.zeros((1, 2))

    rot_key = "current_" + hand + "_mano_rot"
    if rot_key not in sample and "current_" + hand + "_hand_pose/global_orient" in sample:
      rot_key = "current_" + hand + "_hand_pose/global_orient"
    if rot_key in sample and len(sample[rot_key]) > 0:
      single_hand_rot = torch.tensor(sample[rot_key]).reshape(-1, 3)
    else:
      single_hand_rot = torch.zeros((1, 3))

    kps_key = "current_" + hand + "_mano_kps3d"
    if kps_key in sample and len(sample[kps_key]) > 0:
      single_handkp_3d = torch.tensor(sample[kps_key]).reshape(-1, 21, 3)
    else:
      single_handkp_3d = torch.zeros((1, 21, 3))

    param_key = "current_" + hand + "_mano_parameters"
    if param_key not in sample and "current_" + hand + "_hand_pose/mano_parameters" in sample:
      param_key = "current_" + hand + "_hand_pose/mano_parameters"
    if param_key in sample and len(sample[param_key]) > 0:
      hand_dof = torch.tensor(sample[param_key]).reshape(-1, 15)
    else:
      hand_dof = torch.zeros((1, 15))

    ft_key = "current_" + hand + "_finger_tip_cam_pos"
    if ft_key in sample and len(sample[ft_key]) > 0:
      hand_finger_tip = torch.tensor(sample[ft_key]).reshape(-1, 5, 3)
    else:
      hand_finger_tip = torch.zeros((1, 5, 3))

    return valid_mask, \
      single_ee_3d, \
      single_ee_2d, \
      single_hand_rot, \
      single_handkp_3d, \
      hand_finger_tip, \
      hand_dof

  def get_future_hand_data(
    self, sample, hand, future_step, future_idx
  ) -> Sequence[torch.Tensor]:

    valid_mask = torch.zeros((1, 1))

    trans_key = "future_" + hand + "_mano_trans"
    if trans_key in sample and len(sample[trans_key]) > 0:
      max_len = np.array(sample[trans_key]).reshape(-1, 3).shape[0]
      target_idx = min(future_idx * (future_step + 1), max_len - 1)
      single_ee_3d_label = torch.tensor(sample[trans_key]).reshape(-1, 3)[target_idx].reshape(1, 3)
    else:
      target_idx = 0
      single_ee_3d_label = torch.zeros((1, 3))

    ee_2d_key = "future_" + hand + "_mano_ee_2d"
    if ee_2d_key in sample and len(sample[ee_2d_key]) > 0:
      max_len = np.array(sample[ee_2d_key]).reshape(-1, 2).shape[0]
      t_idx = min(future_idx * (future_step + 1), max_len - 1)
      single_ee_2d_label = torch.tensor(sample[ee_2d_key]).reshape(-1, 2)[t_idx].reshape(1, 2)
    else:
      single_ee_2d_label = torch.zeros((1, 2))

    kps_key = "future_" + hand + "_mano_kps3d"
    if kps_key in sample and len(sample[kps_key]) > 0:
      max_len = np.array(sample[kps_key]).reshape(-1, 21, 3).shape[0]
      t_idx = min(future_idx * (future_step + 1), max_len - 1)
      single_handkp_3d_label = torch.tensor(sample[kps_key]).reshape(-1, 21, 3)[t_idx].reshape(1, 21, 3)
    else:
      single_handkp_3d_label = torch.zeros((1, 21, 3))

    param_key = "future_" + hand + "_mano_parameters"
    if param_key in sample and len(sample[param_key]) > 0:
      max_len = np.array(sample[param_key]).reshape(-1, 15).shape[0]
      t_idx = min(future_idx * (future_step + 1), max_len - 1)
      hand_dof = torch.tensor(sample[param_key]).reshape(-1, 15)[t_idx]
    else:
      hand_dof = torch.zeros(15)

    flag_key = "future_" + hand + "_flag"
    if flag_key in sample and len(sample[flag_key]) > 0:
      max_len = np.array(sample[flag_key]).shape[0]
      t_idx = min(future_idx * (future_step + 1), max_len - 1)
      valid_mask = torch.tensor(sample[flag_key]).reshape(-1, 1)[t_idx].unsqueeze(-1).reshape(1, 1)
    else:
      valid_mask = torch.zeros((1, 1))

    rot_key = "future_" + hand + "_mano_rot"
    if rot_key in sample and len(sample[rot_key]) > 0:
      max_len = np.array(sample[rot_key]).reshape(-1, 3).shape[0]
      t_idx = min(future_idx * (future_step + 1), max_len - 1)
      single_ee_rot_label = torch.tensor(sample[rot_key]).reshape(-1, 3)[t_idx].reshape(1, 3)
    else:
      single_ee_rot_label = torch.zeros((1, 3))

    return valid_mask, \
      single_ee_3d_label, \
      single_ee_2d_label, \
      hand_dof, \
      single_ee_rot_label, \
      single_handkp_3d_label

    # single_handkp_3d_label = torch.tensor(
    #     sample["future_"+ hand + "_mano_kps3d"].reshape(-1, 21, 3)[target_idx]
    # ).reshape(1, 21, 3)

    return valid_mask, \
      single_ee_3d_label, \
      single_ee_2d_label, \
      hand_dof, \
      single_ee_rot_label, \
      single_handkp_3d_label

  def get_current_language_label(self, sample):
    if "language_label" in sample:
      return sample["language_label"]
    return sample["instruction"]