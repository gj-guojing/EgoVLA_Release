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
import argparse

from omni.isaac.lab.app import AppLauncher

parser = argparse.ArgumentParser(description="Expert trajectory generator and interactive preview for Copy-Stack-Can.")
parser.add_argument("--loop", action="store_true", default=False, help="Continuously loop the demonstration in GUI.")
parser.add_argument("--no_video", action="store_true", default=False, help="Disable video recording.")
parser.add_argument("--no_pause", action="store_true", default=False, help="Do not keep simulation window open after trajectory finishes.")
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()

# Enable cameras if video recording or GUI viewport is needed
if not args_cli.no_video or not args_cli.headless:
    args_cli.enable_cameras = True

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
    """
    计算起点与终点之间的三维三次贝塞尔平滑空间拱形弧线点:
    - p_start: 弧线起点 (X, Y, Z)
    - p_end: 弧线终点 (X, Y, Z)
    - peak_z: 期望空中最高峰值高度 (严格锁死为 1.280m)
    - t: 归一化插值进度 [0, 1]
    
    采用解析反解控制点高度公式:
    H_ctrl = (4/3) * peak_z - (Z_start + Z_end) / 6
    两端控制点垂直对齐，保证纯垂直进出，中间完美平滑隆起至 peak_z
    """
    z0 = float(p_start[2])
    z3 = float(p_end[2])
    h_ctrl = (4.0 / 3.0) * float(peak_z) - (z0 + z3) / 6.0

    p0 = np.array(p_start, dtype=np.float32)
    p1 = np.array([p_start[0], p_start[1], h_ctrl], dtype=np.float32)
    p2 = np.array([p_end[0], p_end[1], h_ctrl], dtype=np.float32)
    p3 = np.array(p_end, dtype=np.float32)

    inv_t = 1.0 - t
    return (inv_t**3) * p0 + 3.0 * (inv_t**2) * t * p1 + 3.0 * inv_t * (t**2) * p2 + (t**3) * p3

def execute_trajectory(env, env_unwrapped, ik_controllers, buffers, video_writer=None):
    left_ik_controller, right_ik_controller = ik_controllers
    left_ik_commands_world, left_ik_commands_robot, right_ik_commands_world, right_ik_commands_robot, action = buffers

    left_ee_idle = np.array([0.15, 0.22, 1.24, 0.7071, 0.0, 0.0, 0.7071], dtype=np.float32)
    left_hand_idle = np.array([0.22, 0.22, 0.27, 0.27, 0.45, 0.45, 0.38, 0.38, 0.20, 0.15, 0.25, 0.37], dtype=np.float32)

    # Official home stance
    right_ee_home = np.array([0.125, -0.212, 1.224, -0.244, 0.667, -0.693, -0.123], dtype=np.float32)

    # 灵巧手关键姿态 (从 tuned_grasp_config.json 固化的成熟参数)
    hand_home = np.array([0.24, 0.25, 0.73, 0.74, 0.32, 0.32, 0.77, 0.77, -0.06, 0.07, 0.13, 0.18], dtype=np.float32)
    hand_open = np.array([0.17, 0.17, 0.15, 0.14, 0.44, 0.44, 0.28, 0.28, 0.52, 0.00, 0.00, 0.00], dtype=np.float32)
    # 固化的 55% 牢固抓握开合姿态 (Firm Grasp)
    hand_grasp = np.array([0.82, 0.82, 0.81, 0.81, 0.94, 0.94, 0.87, 0.87, 0.92, 0.11, 0.28, 0.55], dtype=np.float32)
    # 纸箱内微张手释放姿态
    hand_release = np.array([0.23, 0.23, 0.22, 0.22, 0.46, 0.46, 0.35, 0.35, 0.20, 0.00, 0.00, 0.00], dtype=np.float32)

    # 1. Warm-up settling steps (ensures RTX shaders/textures are fully compiled)
    for _ in range(25):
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

    # 读取当前物体精确世界坐标 (无论是否开启了位置随机化)
    can_pos = env_unwrapped.can.data.root_state_w[0, :3].cpu().numpy().copy()
    box_pos = env_unwrapped.plate.data.root_state_w[0, :3].cpu().numpy().copy()

    # 调优验证通过的最优抓取四元数与纸箱放置四元数
    grasp_quat = np.array([0.1492, 0.6530, -0.7207, 0.1786], dtype=np.float32)
    lift_quat  = grasp_quat.copy() # 严格锁定抓取姿态，垂直纯物理抬升
    place_quat = np.array([0.1210, 0.7840, -0.4920, 0.3600], dtype=np.float32)

    # 独立空间偏置 (解耦抓取与放置)
    grasp_offset = np.array([-0.1338, -0.0458, 0.0125], dtype=np.float32)
    place_offset = np.array([-0.1243, -0.0951, 0.0850], dtype=np.float32)

    # 空间航点定义 (首尾垂直微保护 + 核心转场三维贝塞尔平滑空间拱形飞跃)
    pregrasp_hover = np.array([can_pos[0] + grasp_offset[0] - 0.12, can_pos[1] + grasp_offset[1], can_pos[2] + grasp_offset[2] + 0.04], dtype=np.float32)
    grasp_ee_pos   = np.array([can_pos[0] + grasp_offset[0], can_pos[1] + grasp_offset[1], can_pos[2] + grasp_offset[2]], dtype=np.float32)
    place_pos      = np.array([box_pos[0] + place_offset[0], box_pos[1] + place_offset[1], box_pos[2] + place_offset[2]], dtype=np.float32)

    # 贝塞尔平滑拱形弧线起点与终点 (离盘 6cm 处开始起弧，入箱口 5cm 处结束弧线)
    arch_start_pos = np.array([grasp_ee_pos[0], grasp_ee_pos[1], grasp_ee_pos[2] + 0.06], dtype=np.float32)
    arch_end_pos   = np.array([place_pos[0], place_pos[1], place_pos[2] + 0.05], dtype=np.float32)
    PEAK_LIFT_Z    = 1.280 # 严格锁死空中最高峰值高度为 1.280m

    retract_lift   = np.array([place_pos[0], place_pos[1], 1.260], dtype=np.float32)
    # 无奇点避障回缩航点
    retract_via1   = np.array([0.286, -0.212, 1.229, 0.027, 0.747, -0.590, 0.306], dtype=np.float32)

    # 帧数规划 (融合为 10 阶段高效平滑流程: 垂直微抬 -> 贝塞尔空中平滑飞越 -> 垂直平稳入箱)
    T_APPROACH1 = 30  # 1. 进场预对准点 (手指展开)
    T_APPROACH2 = 25  # 2. 沿中轴直线推入包络可乐
    T_GRASP     = 25  # 3. 闭合手指牢固握紧
    T_LIFT_PREP = 15  # 4. 纯垂直微抬 6cm 稳健离盘 (消除侧向剪切，杜绝蹭盘)
    T_ARCH      = 55  # 5. 三维三次贝塞尔平滑空间拱形飞跃 (空中一气呵成，峰值严格1.28m)
    T_LOWER_BOX = 20  # 6. 纯垂直微降 5cm 就位于箱底放置点
    T_RELEASE   = 25  # 7. 微张手指释放可乐
    T_RETRACT1  = 20  # 8. 手臂垂直升出纸箱
    T_RETRACT2  = 25  # 9. 避障回缩过渡
    T_RETRACT3  = 20  # 10. 平稳返回待机站姿

    total_steps = T_APPROACH1 + T_APPROACH2 + T_GRASP + T_LIFT_PREP + T_ARCH + T_LOWER_BOX + T_RELEASE + T_RETRACT1 + T_RETRACT2 + T_RETRACT3

    success_triggered = False

    for step in range(total_steps):
        phase_name = ""

        if step < T_APPROACH1:
            phase_name = "1. Approach Hover"
            alpha = step / float(T_APPROACH1)
            ee_pos = interpolate(right_ee_home[:3], pregrasp_hover, alpha)
            ee_quat = quat_slerp(right_ee_home[3:7], grasp_quat, alpha)
            hand_dof = interpolate(hand_home, hand_open, alpha)

        elif step < T_APPROACH1 + T_APPROACH2:
            phase_name = "2. Enclose Can"
            alpha = (step - T_APPROACH1) / float(T_APPROACH2)
            ee_pos = interpolate(pregrasp_hover, grasp_ee_pos, alpha)
            ee_quat = grasp_quat.copy()
            hand_dof = hand_open.copy()

        elif step < T_APPROACH1 + T_APPROACH2 + T_GRASP:
            phase_name = "3. Firm Grasp"
            alpha = (step - T_APPROACH1 - T_APPROACH2) / float(T_GRASP)
            ee_pos = grasp_ee_pos.copy()
            ee_quat = grasp_quat.copy()
            hand_dof = interpolate(hand_open, hand_grasp, alpha)

        elif step < T_APPROACH1 + T_APPROACH2 + T_GRASP + T_LIFT_PREP:
            phase_name = "4. Vertical Lift Prep (6cm)"
            alpha = (step - T_APPROACH1 - T_APPROACH2 - T_GRASP) / float(T_LIFT_PREP)
            ee_pos = interpolate(grasp_ee_pos, arch_start_pos, alpha)
            ee_quat = lift_quat.copy() # 严格锁死姿态
            hand_dof = hand_grasp.copy()

        elif step < T_APPROACH1 + T_APPROACH2 + T_GRASP + T_LIFT_PREP + T_ARCH:
            phase_name = "5. Bezier Arch Flight (Peak 1.28m)"
            alpha = (step - T_APPROACH1 - T_APPROACH2 - T_GRASP - T_LIFT_PREP) / float(T_ARCH)
            smooth_alpha = 0.5 * (1.0 - np.cos(alpha * np.pi))
            ee_pos = compute_bezier_arch_point(arch_start_pos, arch_end_pos, PEAK_LIFT_Z, smooth_alpha)
            ee_quat = quat_slerp(lift_quat, place_quat, smooth_alpha)
            hand_dof = hand_grasp.copy()

        elif step < T_APPROACH1 + T_APPROACH2 + T_GRASP + T_LIFT_PREP + T_ARCH + T_LOWER_BOX:
            phase_name = "6. Lower into Box (5cm)"
            alpha = (step - T_APPROACH1 - T_APPROACH2 - T_GRASP - T_LIFT_PREP - T_ARCH) / float(T_LOWER_BOX)
            ee_pos = interpolate(arch_end_pos, place_pos, alpha)
            ee_quat = place_quat.copy()
            hand_dof = hand_grasp.copy()

        elif step < T_APPROACH1 + T_APPROACH2 + T_GRASP + T_LIFT_PREP + T_ARCH + T_LOWER_BOX + T_RELEASE:
            phase_name = "7. Release Fingers"
            alpha = (step - T_APPROACH1 - T_APPROACH2 - T_GRASP - T_LIFT_PREP - T_ARCH - T_LOWER_BOX) / float(T_RELEASE)
            ee_pos = place_pos.copy()
            ee_quat = place_quat.copy()
            hand_dof = interpolate(hand_grasp, hand_release, alpha)

        elif step < T_APPROACH1 + T_APPROACH2 + T_GRASP + T_LIFT_PREP + T_ARCH + T_LOWER_BOX + T_RELEASE + T_RETRACT1:
            phase_name = "8. Ascend Out of Box"
            alpha = (step - T_APPROACH1 - T_APPROACH2 - T_GRASP - T_LIFT_PREP - T_ARCH - T_LOWER_BOX - T_RELEASE) / float(T_RETRACT1)
            ee_pos = interpolate(place_pos, retract_lift, alpha)
            ee_quat = place_quat.copy()
            hand_dof = hand_release.copy()

        elif step < T_APPROACH1 + T_APPROACH2 + T_GRASP + T_LIFT_PREP + T_ARCH + T_LOWER_BOX + T_RELEASE + T_RETRACT1 + T_RETRACT2:
            phase_name = "9. Retract via point 1"
            alpha = (step - T_APPROACH1 - T_APPROACH2 - T_GRASP - T_LIFT_PREP - T_ARCH - T_LOWER_BOX - T_RELEASE - T_RETRACT1) / float(T_RETRACT2)
            ee_pos = interpolate(retract_lift, retract_via1[:3], alpha)
            ee_quat = quat_slerp(place_quat, retract_via1[3:7], alpha)
            hand_dof = interpolate(hand_release, hand_home, alpha)

        else:
            phase_name = "10. Return Home"
            alpha = (step - T_APPROACH1 - T_APPROACH2 - T_GRASP - T_LIFT_PREP - T_ARCH - T_LOWER_BOX - T_RELEASE - T_RETRACT1 - T_RETRACT2) / float(T_RETRACT3)
            ee_pos = interpolate(retract_via1[:3], right_ee_home[:3], alpha)
            ee_quat = quat_slerp(retract_via1[3:7], right_ee_home[3:7], alpha)
            hand_dof = hand_home.copy()

        # 纯物理接触抓取：彻底移除人工 write_root_state_to_sim 坐标覆写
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

        curr_can_pos = env_unwrapped.can.data.root_state_w[0, :3].cpu().numpy()
        is_success = bool(env_results[0]["success"].item()) if "success" in env_results[0] else False
        if is_success:
            success_triggered = True

        if video_writer is not None:
            rgb_frame = env_results[0]["fixed_rgb"][0].cpu().numpy()[:, :, ::-1].copy()
            cv2.putText(rgb_frame, "Task: Copy-Stack-Can (Industrial Scene)", (30, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2)
            cv2.putText(rgb_frame, f"Phase: {phase_name} [Step {step:03d}/{total_steps}]", (30, 80), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)
            cv2.putText(rgb_frame, f"EE Pos:  [{ee_pos[0]:.3f}, {ee_pos[1]:.3f}, {ee_pos[2]:.3f}]", (30, 120), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (200, 200, 200), 2)
            cv2.putText(rgb_frame, f"Can Pos: [{curr_can_pos[0]:.3f}, {curr_can_pos[1]:.3f}, {curr_can_pos[2]:.3f}]", (30, 155), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (200, 200, 200), 2)
            status_color = (0, 255, 0) if is_success else (0, 165, 255)
            status_text = "SUCCESS: 1.0 (PLACED IN BOX)" if is_success else f"In Progress (Dist to Box: {np.linalg.norm(curr_can_pos[:2] - box_pos[:2]):.3f}m)"
            cv2.putText(rgb_frame, status_text, (30, 195), cv2.FONT_HERSHEY_SIMPLEX, 0.8, status_color, 2)
            video_writer.write(rgb_frame)

        if step % 25 == 0 or is_success:
            print(f"Step {step:03d}: Phase='{phase_name}', Can={np.round(curr_can_pos, 3)}, Success={is_success}", flush=True)

    return success_triggered

def main():
    task_name = "Humanoid-Copy-Stack-Can-v0"
    output_dir = "/home/guojing/GitRepo/EgoVLA_Release/video_output/expert_demo_copy_stack_can"
    os.makedirs(output_dir, exist_ok=True)
    video_path = os.path.join(output_dir, "expert_copy_stack_can_single.mp4")

    print(f"=== INITIALIZING {task_name} EXPERT DEMO GENERATION ===", flush=True)
    env_cfg = parse_env_cfg(task_name, num_envs=1)
    env_cfg.episode_length_s = 60.0
    env_cfg.randomize = False

    env = gym.make(task_name, cfg=env_cfg)
    env_unwrapped = env.unwrapped
    env_unwrapped.cfg.randomize_idx = 0
    env.reset()

    # Differential IK controllers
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

    video_writer = None
    if not args_cli.no_video:
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        video_writer = cv2.VideoWriter(video_path, fourcc, 30, (1280, 720))

    if args_cli.loop:
        print("=== RUNNING IN CONTINUOUS GUI LOOP MODE (Press Ctrl+C to stop) ===")
        loop_count = 0
        while simulation_app.is_running():
            loop_count += 1
            print(f"\n--- Starting Episode Loop #{loop_count} ---")
            env.reset()
            execute_trajectory(env, env_unwrapped, ik_controllers, buffers, video_writer=None)
    else:
        success = execute_trajectory(env, env_unwrapped, ik_controllers, buffers, video_writer=video_writer)
        if video_writer is not None:
            video_writer.release()
            print(f"\n=== Video demonstration saved to: {video_path} ===")

        if not args_cli.headless and not args_cli.no_pause:
            print("\nTrajectory finished! Simulation window will stay open for inspection. Close window or press Ctrl+C to exit.")
            while simulation_app.is_running():
                env.step(action)

    env.close()
    simulation_app.close()

if __name__ == "__main__":
    main()
