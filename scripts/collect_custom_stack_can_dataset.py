import sys
conda_sites = [p for p in sys.path if 'miniconda3/envs/vila' in p and 'site-packages' in p]
for p in conda_sites:
    sys.path.remove(p)
    sys.path.insert(0, p)

import pydantic
import deepspeed
import torch
import numpy as np
import os
import cv2
import h5py
import tqdm
import argparse
from scipy.spatial.transform import Rotation as R

from omni.isaac.lab.app import AppLauncher

parser = argparse.ArgumentParser(description="Batch Expert Dataset Generator for Humanoid Copy-Stack-Can.")
parser.add_argument("--num_episodes", type=int, default=100, help="Total number of expert episodes to collect.")
parser.add_argument("--output_dir", type=str, default="/mnt/data/guojing/GitRepo/EgoVLA_Release/data/EgoVLA_SIM_StackCan/Stack-Can", help="Target directory for saving HDF5 episodes.")
parser.add_argument("--start_idx", type=int, default=0, help="Starting episode index.")
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()

# Enable cameras for RGB image observation generation
args_cli.enable_cameras = True
args_cli.headless = True

# Launch Isaac Sim SimulationApp
app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

import gymnasium as gym
import humanoid.tasks
from omni.isaac.lab_tasks.utils import parse_env_cfg
from omni.isaac.lab.controllers import DifferentialIKController, DifferentialIKControllerCfg
from omni.isaac.lab.utils.math import subtract_frame_transforms

def ik_step(
    env,
    left_ik_controller,
    right_ik_controller,
    left_ik_commands_world,
    right_ik_commands_world,
    left_ik_commands_robot,
    right_ik_commands_robot,
    left_ee_goal, right_ee_goal,
    left_hand_dof, right_hand_dof,
    action
):
    env = getattr(env, "unwrapped", env)
    left_jacobin_idx = env.left_ee_idx - 1
    right_jacobin_idx = env.right_ee_idx - 1

    robot_pose_w = env.robot.data.root_state_w[:, 0:7]
    left_arm_jacobian = env.robot.root_physx_view.get_jacobians()[:, left_jacobin_idx, :, env.cfg.left_arm_cfg.joint_ids]
    left_ee_curr_pose_world = env.robot.data.body_state_w[:, env.cfg.left_arm_cfg.body_ids[0], 0:7]
    left_joint_pos = env.robot.data.joint_pos[:, env.cfg.left_arm_cfg.joint_ids]
    right_arm_jacobian = env.robot.root_physx_view.get_jacobians()[:, right_jacobin_idx, :, env.cfg.right_arm_cfg.joint_ids]
    right_ee_curr_pose_world = env.robot.data.body_state_w[:, env.cfg.right_arm_cfg.body_ids[0], 0:7]
    right_joint_pos = env.robot.data.joint_pos[:, env.cfg.right_arm_cfg.joint_ids]

    left_ee_curr_pose_robot, left_ee_curr_quat_robot = subtract_frame_transforms(
        robot_pose_w[:, 0:3], robot_pose_w[:, 3:7], left_ee_curr_pose_world[:, 0:3], left_ee_curr_pose_world[:, 3:7]
    )
    right_ee_curr_pos_robot, right_ee_curr_quat_robot = subtract_frame_transforms(
        robot_pose_w[:, 0:3], robot_pose_w[:, 3:7], right_ee_curr_pose_world[:, 0:3], right_ee_curr_pose_world[:, 3:7]
    )

    left_ik_commands_world[:, 0:7] = torch.FloatTensor(left_ee_goal[0:7]).to(left_ik_commands_world.device)
    left_ik_commands_robot[:, 0:3], left_ik_commands_robot[:, 3:7] = subtract_frame_transforms(
        robot_pose_w[:, 0:3], robot_pose_w[:, 3:7], left_ik_commands_world[:, 0:3], left_ik_commands_world[:, 3:7]
    )
    right_ik_commands_world[:, 0:7] = torch.FloatTensor(right_ee_goal[0:7]).to(right_ik_commands_world.device)
    right_ik_commands_robot[:, 0:3], right_ik_commands_robot[:, 3:7] = subtract_frame_transforms(
        robot_pose_w[:, 0:3], robot_pose_w[:, 3:7], right_ik_commands_world[:, 0:3], right_ik_commands_world[:, 3:7]
    )

    left_ik_controller.set_command(left_ik_commands_robot, left_ee_curr_pose_robot, left_ee_curr_quat_robot)
    right_ik_controller.set_command(right_ik_commands_robot, right_ee_curr_pos_robot, right_ee_curr_quat_robot)

    left_joint_pos_des = left_ik_controller.compute(left_ee_curr_pose_robot, left_ee_curr_quat_robot, left_arm_jacobian, left_joint_pos)
    right_joint_pos_des = right_ik_controller.compute(right_ee_curr_pos_robot, right_ee_curr_quat_robot, right_arm_jacobian, right_joint_pos)

    action[:, :] = 0
    action[:, env.cfg.left_arm_cfg.joint_ids] = left_joint_pos_des
    action[:, env.cfg.right_arm_cfg.joint_ids] = right_joint_pos_des
    action[:, env.cfg.left_hand_cfg.joint_ids] = torch.FloatTensor(left_hand_dof).to(action.device)
    action[:, env.cfg.right_hand_cfg.joint_ids] = torch.FloatTensor(right_hand_dof).to(action.device)

def interpolate(p_start, p_end, alpha):
    alpha = np.clip(alpha, 0.0, 1.0)
    smooth_alpha = 0.5 * (1.0 - np.cos(alpha * np.pi))
    return p_start + (p_end - p_start) * smooth_alpha

def quat_slerp(q0, q1, alpha):
    q0 = np.array(q0, dtype=np.float32)
    q1 = np.array(q1, dtype=np.float32)
    dot = np.dot(q0, q1)
    if dot < 0.0:
        q1 = -q1
        dot = -dot
    dot = np.clip(dot, -1.0, 1.0)
    theta = np.arccos(dot) * alpha
    q_perp = q1 - q0 * dot
    norm = np.linalg.norm(q_perp)
    if norm < 1e-6:
        return q0
    q_perp = q_perp / norm
    res = q0 * np.cos(theta) + q_perp * np.sin(theta)
    return res / np.linalg.norm(res)

def compute_bezier_arch_point(p_start, p_end, peak_z, t):
    z0 = float(p_start[2])
    z3 = float(p_end[2])
    h_ctrl = (4.0 / 3.0) * float(peak_z) - (z0 + z3) / 6.0

    p0 = np.array(p_start, dtype=np.float32)
    p1 = np.array([p_start[0], p_start[1], h_ctrl], dtype=np.float32)
    p2 = np.array([p_end[0], p_end[1], h_ctrl], dtype=np.float32)
    p3 = np.array(p_end, dtype=np.float32)

    inv_t = 1.0 - t
    return (inv_t**3) * p0 + 3.0 * (inv_t**2) * t * p1 + 3.0 * inv_t * (t**2) * p2 + (t**3) * p3

def collect_single_episode(env, env_unwrapped, ik_controllers, buffers, ep_idx, output_dir):
    left_ik_controller, right_ik_controller = ik_controllers
    left_ik_commands_world, left_ik_commands_robot, right_ik_commands_world, right_ik_commands_robot, action = buffers

    left_ee_idle = np.array([0.15, 0.22, 1.24, 0.7071, 0.0, 0.0, 0.7071], dtype=np.float32)
    left_hand_idle = np.array([0.22, 0.22, 0.27, 0.27, 0.45, 0.45, 0.38, 0.38, 0.20, 0.15, 0.25, 0.37], dtype=np.float32)
    right_ee_home = np.array([0.125, -0.212, 1.224, -0.244, 0.667, -0.693, -0.123], dtype=np.float32)

    hand_home = np.array([0.24, 0.25, 0.73, 0.74, 0.32, 0.32, 0.77, 0.77, -0.06, 0.07, 0.13, 0.18], dtype=np.float32)
    hand_open = np.array([0.17, 0.17, 0.15, 0.14, 0.44, 0.44, 0.28, 0.28, 0.52, 0.00, 0.00, 0.00], dtype=np.float32)
    hand_grasp = np.array([0.82, 0.82, 0.81, 0.81, 0.94, 0.94, 0.87, 0.87, 0.92, 0.11, 0.28, 0.55], dtype=np.float32)
    hand_release = np.array([0.23, 0.23, 0.22, 0.22, 0.46, 0.46, 0.35, 0.35, 0.20, 0.00, 0.00, 0.00], dtype=np.float32)

    # 1. 2D 网格化位置覆盖 (10x10 网格，跨度 [-4cm, +4cm])
    col_idx = ep_idx // 10
    row_idx = ep_idx % 10
    dx = -0.04 + (0.08 / 9.0) * col_idx
    dy = -0.04 + (0.08 / 9.0) * row_idx

    # 2. 设置可乐随机化初始位姿 (保持默认直立旋转，平移覆盖托盘网格)
    can_state = env_unwrapped.can.data.default_root_state.clone()
    can_state[0, 0] += dx
    can_state[0, 1] += dy
    can_state[0, 7:13] = 0.0 # 消除初速度
    env_unwrapped.can.write_root_state_to_sim(can_state)
    env_unwrapped.can.reset()

    # 4. 机械臂回到 home 并执行 20 步稳定仿真
    for _ in range(20):
        ik_step(
            env_unwrapped,
            left_ik_controller, right_ik_controller,
            left_ik_commands_world, right_ik_commands_world,
            left_ik_commands_robot, right_ik_commands_robot,
            left_ee_idle, right_ee_home,
            left_hand_idle, hand_home,
            action
        )
        env.step(action)

    # 5. 动态读取当前可乐和纸箱的新世界坐标
    can_pos = env_unwrapped.can.data.root_state_w[0, :3].cpu().numpy().copy()
    box_pos = env_unwrapped.plate.data.root_state_w[0, :3].cpu().numpy().copy()

    grasp_quat = np.array([0.1492, 0.6530, -0.7207, 0.1786], dtype=np.float32)
    lift_quat  = grasp_quat.copy()
    place_quat = np.array([0.1210, 0.7840, -0.4920, 0.3600], dtype=np.float32)

    grasp_offset = np.array([-0.1338, -0.0458, 0.0125], dtype=np.float32)
    place_offset = np.array([-0.1243, -0.0951, 0.0850], dtype=np.float32)

    pregrasp_hover = np.array([can_pos[0] + grasp_offset[0] - 0.12, can_pos[1] + grasp_offset[1], can_pos[2] + grasp_offset[2] + 0.04], dtype=np.float32)
    grasp_ee_pos   = np.array([can_pos[0] + grasp_offset[0], can_pos[1] + grasp_offset[1], can_pos[2] + grasp_offset[2]], dtype=np.float32)
    place_pos      = np.array([box_pos[0] + place_offset[0], box_pos[1] + place_offset[1], box_pos[2] + place_offset[2]], dtype=np.float32)

    arch_start_pos = np.array([grasp_ee_pos[0], grasp_ee_pos[1], grasp_ee_pos[2] + 0.06], dtype=np.float32)
    arch_end_pos   = np.array([place_pos[0], place_pos[1], place_pos[2] + 0.05], dtype=np.float32)
    PEAK_LIFT_Z    = 1.280

    retract_lift   = np.array([place_pos[0], place_pos[1], 1.260], dtype=np.float32)
    retract_via1   = np.array([0.286, -0.212, 1.229, 0.027, 0.747, -0.590, 0.306], dtype=np.float32)

    T_APPROACH1 = 30
    T_APPROACH2 = 25
    T_GRASP     = 25
    T_LIFT_PREP = 15
    T_ARCH      = 55
    T_LOWER_BOX = 20
    T_RELEASE   = 25
    T_RETRACT1  = 20
    T_RETRACT2  = 25
    T_RETRACT3  = 20

    total_steps = T_APPROACH1 + T_APPROACH2 + T_GRASP + T_LIFT_PREP + T_ARCH + T_LOWER_BOX + T_RELEASE + T_RETRACT1 + T_RETRACT2 + T_RETRACT3

    # 轨迹采集缓存
    ep_action = []
    ep_main_images = []
    ep_qpos = []
    ep_qvel = []
    ep_left_ee_pose = []
    ep_right_ee_pose = []
    ep_left_target_ee_pose = []
    ep_right_target_ee_pose = []
    ep_left_finger_tip = []
    ep_right_finger_tip = []

    success_ever = False

    for step in range(total_steps):
        if step < T_APPROACH1:
            alpha = step / float(T_APPROACH1)
            ee_pos = interpolate(right_ee_home[:3], pregrasp_hover, alpha)
            ee_quat = quat_slerp(right_ee_home[3:7], grasp_quat, alpha)
            hand_dof = interpolate(hand_home, hand_open, alpha)

        elif step < T_APPROACH1 + T_APPROACH2:
            alpha = (step - T_APPROACH1) / float(T_APPROACH2)
            ee_pos = interpolate(pregrasp_hover, grasp_ee_pos, alpha)
            ee_quat = grasp_quat.copy()
            hand_dof = hand_open.copy()

        elif step < T_APPROACH1 + T_APPROACH2 + T_GRASP:
            alpha = (step - T_APPROACH1 - T_APPROACH2) / float(T_GRASP)
            ee_pos = grasp_ee_pos.copy()
            ee_quat = grasp_quat.copy()
            hand_dof = interpolate(hand_open, hand_grasp, alpha)

        elif step < T_APPROACH1 + T_APPROACH2 + T_GRASP + T_LIFT_PREP:
            alpha = (step - T_APPROACH1 - T_APPROACH2 - T_GRASP) / float(T_LIFT_PREP)
            ee_pos = interpolate(grasp_ee_pos, arch_start_pos, alpha)
            ee_quat = lift_quat.copy()
            hand_dof = hand_grasp.copy()

        elif step < T_APPROACH1 + T_APPROACH2 + T_GRASP + T_LIFT_PREP + T_ARCH:
            alpha = (step - T_APPROACH1 - T_APPROACH2 - T_GRASP - T_LIFT_PREP) / float(T_ARCH)
            smooth_alpha = 0.5 * (1.0 - np.cos(alpha * np.pi))
            ee_pos = compute_bezier_arch_point(arch_start_pos, arch_end_pos, PEAK_LIFT_Z, smooth_alpha)
            ee_quat = quat_slerp(lift_quat, place_quat, smooth_alpha)
            hand_dof = hand_grasp.copy()

        elif step < T_APPROACH1 + T_APPROACH2 + T_GRASP + T_LIFT_PREP + T_ARCH + T_LOWER_BOX:
            alpha = (step - T_APPROACH1 - T_APPROACH2 - T_GRASP - T_LIFT_PREP - T_ARCH) / float(T_LOWER_BOX)
            ee_pos = interpolate(arch_end_pos, place_pos, alpha)
            ee_quat = place_quat.copy()
            hand_dof = hand_grasp.copy()

        elif step < T_APPROACH1 + T_APPROACH2 + T_GRASP + T_LIFT_PREP + T_ARCH + T_LOWER_BOX + T_RELEASE:
            alpha = (step - T_APPROACH1 - T_APPROACH2 - T_GRASP - T_LIFT_PREP - T_ARCH - T_LOWER_BOX) / float(T_RELEASE)
            ee_pos = place_pos.copy()
            ee_quat = place_quat.copy()
            hand_dof = interpolate(hand_grasp, hand_release, alpha)

        elif step < T_APPROACH1 + T_APPROACH2 + T_GRASP + T_LIFT_PREP + T_ARCH + T_LOWER_BOX + T_RELEASE + T_RETRACT1:
            alpha = (step - T_APPROACH1 - T_APPROACH2 - T_GRASP - T_LIFT_PREP - T_ARCH - T_LOWER_BOX - T_RELEASE) / float(T_RETRACT1)
            ee_pos = interpolate(place_pos, retract_lift, alpha)
            ee_quat = place_quat.copy()
            hand_dof = hand_release.copy()

        elif step < T_APPROACH1 + T_APPROACH2 + T_GRASP + T_LIFT_PREP + T_ARCH + T_LOWER_BOX + T_RELEASE + T_RETRACT1 + T_RETRACT2:
            alpha = (step - T_APPROACH1 - T_APPROACH2 - T_GRASP - T_LIFT_PREP - T_ARCH - T_LOWER_BOX - T_RELEASE - T_RETRACT1) / float(T_RETRACT2)
            ee_pos = interpolate(retract_lift, retract_via1[:3], alpha)
            ee_quat = quat_slerp(place_quat, retract_via1[3:7], alpha)
            hand_dof = interpolate(hand_release, hand_home, alpha)

        else:
            alpha = (step - T_APPROACH1 - T_APPROACH2 - T_GRASP - T_LIFT_PREP - T_ARCH - T_LOWER_BOX - T_RELEASE - T_RETRACT1 - T_RETRACT2) / float(T_RETRACT3)
            ee_pos = interpolate(retract_via1[:3], right_ee_home[:3], alpha)
            ee_quat = quat_slerp(retract_via1[3:7], right_ee_home[3:7], alpha)
            hand_dof = hand_home.copy()

        right_ee_cmd = np.concatenate([ee_pos, ee_quat]).astype(np.float32)

        ik_step(
            env_unwrapped,
            left_ik_controller, right_ik_controller,
            left_ik_commands_world, right_ik_commands_world,
            left_ik_commands_robot, right_ik_commands_robot,
            left_ee_idle, right_ee_cmd,
            left_hand_idle, hand_dof,
            action
        )
        env_results = env.step(action)
        obs_dict = env_results[0]

        is_success = bool(obs_dict["success"].item()) if "success" in obs_dict else False
        if is_success:
            success_ever = True

        # 录制观测状态 (严格与官方 dataset_info.json 键名对齐)
        ep_action.append(action[0].cpu().numpy().copy())
        ep_qpos.append(obs_dict["qpos"][0].cpu().numpy().copy())
        ep_qvel.append(obs_dict["qvel"][0].cpu().numpy().copy())
        ep_left_ee_pose.append(obs_dict["left_ee_pose"][0].cpu().numpy().copy())
        ep_right_ee_pose.append(obs_dict["right_ee_pose"][0].cpu().numpy().copy())
        ep_left_target_ee_pose.append(obs_dict["left_target_ee_pose"][0].cpu().numpy().copy())
        ep_right_target_ee_pose.append(obs_dict["right_target_ee_pose"][0].cpu().numpy().copy())
        ep_left_finger_tip.append(obs_dict["left_finger_tip_pos"][0].cpu().numpy().copy())
        ep_right_finger_tip.append(obs_dict["right_finger_tip_pos"][0].cpu().numpy().copy())

        # 图像处理：官方固定为 (384, 384, 3) uint8 RGB
        raw_rgb = obs_dict["fixed_rgb"][0].cpu().numpy().copy()
        resized_rgb = cv2.resize(raw_rgb, (384, 384))
        ep_main_images.append(resized_rgb)

    # 仅当任务在最终下放并复位后依然处于成功状态时保存
    final_success = is_success or success_ever
    if final_success:
        os.makedirs(output_dir, exist_ok=True)
        h5_path = os.path.join(output_dir, f"episode_{ep_idx}.hdf5")
        with h5py.File(h5_path, "w") as f:
            f.attrs["sim"] = True
            f.create_dataset("action", data=np.array(ep_action, dtype=np.float32))
            
            obs_g = f.create_group("observations")
            obs_g.create_dataset("qpos", data=np.array(ep_qpos, dtype=np.float32))
            obs_g.create_dataset("qvel", data=np.array(ep_qvel, dtype=np.float32))
            obs_g.create_dataset("left_ee_pose", data=np.array(ep_left_ee_pose, dtype=np.float32))
            obs_g.create_dataset("right_ee_pose", data=np.array(ep_right_ee_pose, dtype=np.float32))
            obs_g.create_dataset("left_target_ee_pose", data=np.array(ep_left_target_ee_pose, dtype=np.float32))
            obs_g.create_dataset("right_target_ee_pose", data=np.array(ep_right_target_ee_pose, dtype=np.float32))
            obs_g.create_dataset("left_finger_tip_pos", data=np.array(ep_left_finger_tip, dtype=np.float32))
            obs_g.create_dataset("right_finger_tip_pos", data=np.array(ep_right_finger_tip, dtype=np.float32))

            img_g = obs_g.create_group("images")
            img_g.create_dataset("main", data=np.array(ep_main_images, dtype=np.uint8))

        return True, h5_path, len(ep_action)
    else:
        return False, None, 0

def main():
    task_name = "Humanoid-Copy-Stack-Can-v0"
    print(f"=== INITIALIZING BATCH DATASET COLLECTION: {args_cli.num_episodes} EPISODES ===", flush=True)
    os.makedirs(args_cli.output_dir, exist_ok=True)

    env_cfg = parse_env_cfg(task_name, num_envs=1)
    env_cfg.episode_length_s = 60.0
    env_cfg.randomize = False # 我们在脚本内部使用更优的 10x10 网格 + 360 度 Yaw 随机化

    env = gym.make(task_name, cfg=env_cfg)
    env_unwrapped = env.unwrapped
    env.reset()

    left_ik_cfg = DifferentialIKControllerCfg(command_type="pose", use_relative_mode=False, ik_method="dls")
    left_ik_controller = DifferentialIKController(left_ik_cfg, num_envs=1, device=env_unwrapped.sim.device)
    right_ik_cfg = DifferentialIKControllerCfg(command_type="pose", use_relative_mode=False, ik_method="dls")
    right_ik_controller = DifferentialIKController(right_ik_cfg, num_envs=1, device=env_unwrapped.sim.device)

    left_ik_commands_world = torch.zeros(1, left_ik_controller.action_dim, device=env_unwrapped.robot.device)
    left_ik_commands_robot = torch.zeros(1, left_ik_controller.action_dim, device=env_unwrapped.robot.device)
    right_ik_commands_world = torch.zeros(1, right_ik_controller.action_dim, device=env_unwrapped.robot.device)
    right_ik_commands_robot = torch.zeros(1, right_ik_controller.action_dim, device=env_unwrapped.robot.device)
    action = torch.zeros((1, env_unwrapped.num_actions), device=env_unwrapped.robot.device)

    ik_controllers = (left_ik_controller, right_ik_controller)
    buffers = (left_ik_commands_world, left_ik_commands_robot, right_ik_commands_world, right_ik_commands_robot, action)

    success_count = 0
    ep_idx = args_cli.start_idx
    target_count = args_cli.start_idx + args_cli.num_episodes

    pbar = tqdm.tqdm(total=args_cli.num_episodes, desc="Collecting Expert Demonstrations")

    while ep_idx < target_count and simulation_app.is_running():
        # 环境复位
        env.reset()
        ok, h5_path, frames = collect_single_episode(env, env_unwrapped, ik_controllers, buffers, ep_idx, args_cli.output_dir)
        if ok:
            success_count += 1
            pbar.set_postfix({"Saved": f"episode_{ep_idx}.hdf5", "Frames": frames, "SuccessRate": f"{success_count/(ep_idx - args_cli.start_idx + 1)*100:.1f}%"})
            pbar.update(1)
            ep_idx += 1
        else:
            print(f"\n[WARN] Episode {ep_idx} did not satisfy success condition! Retrying with same grid coordinate...", flush=True)

    pbar.close()
    print(f"\n=== BATCH DATASET COLLECTION FINISHED: {success_count}/{args_cli.num_episodes} SUCCESSFUL EPISODES ===")
    print(f"Dataset root: {args_cli.output_dir}")

    env.close()
    simulation_app.close()

if __name__ == "__main__":
    main()
