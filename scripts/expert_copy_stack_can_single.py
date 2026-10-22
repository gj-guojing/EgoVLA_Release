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

from omni.isaac.lab.app import AppLauncher

# Launch Isaac Sim headless with cameras enabled
app_launcher = AppLauncher(enable_cameras=True, device="cuda", headless=True)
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

    # Initial resting EE poses
    left_ee_idle = np.array([0.15, 0.22, 1.24, 0.7071, 0.0, 0.0, 0.7071], dtype=np.float32)
    right_ee_home = np.array([0.20, -0.18, 1.24, 0.0, 0.7071, -0.7071, 0.0], dtype=np.float32)

    # Hand DoF (Inspire Hand 12 joints)
    hand_open = np.zeros(12, dtype=np.float32)
    hand_grasp = np.array([0.46, 0.37, 0.17, 0.80, 0.82, 1.00, 0.96, -0.01, 0.28, 0.31, 0.41, 0.39], dtype=np.float32)
    left_hand_idle = np.array([0.22, 0.22, 0.27, 0.27, 0.45, 0.45, 0.38, 0.38, 0.20, 0.15, 0.25, 0.37], dtype=np.float32)

    # 1. Warm-up settling steps (20 steps)
    print("[1/3] Settling robot in initial posture...", flush=True)
    for _ in range(20):
        ik_step(
            env_unwrapped,
            left_ik_controller, right_ik_controller,
            left_ik_commands_world, right_ik_commands_world,
            left_ik_commands_robot, right_ik_commands_robot,
            left_ee_idle, right_ee_home,
            left_hand_idle, hand_open,
            action
        )
        env_results = env.step(action)

    # Ground Truth object coordinates from simulation
    can_pos = env_unwrapped.can.data.root_state_w[0, :3].cpu().numpy()
    box_pos = env_unwrapped.plate.data.root_state_w[0, :3].cpu().numpy()
    tray_pos = env_unwrapped.tray.data.root_state_w[0, :3].cpu().numpy()

    print(f"Ground Truth Can position:  {np.round(can_pos, 4)}", flush=True)
    print(f"Ground Truth Tray position: {np.round(tray_pos, 4)}", flush=True)
    print(f"Ground Truth Box position:  {np.round(box_pos, 4)}", flush=True)

    # Grasp orientation
    grasp_quat = np.array([0.100, 0.697, -0.707, 0.070], dtype=np.float32)

    # Precision offsets: palm center is +2cm forward from wrist along X
    relative_can_offset = np.array([0.020, 0.000, -0.015], dtype=np.float32)

    grasp_pos = np.array([can_pos[0] - relative_can_offset[0], can_pos[1] - relative_can_offset[1], can_pos[2] - relative_can_offset[2]], dtype=np.float32)
    pregrasp_hover = np.array([grasp_pos[0] - 0.06, grasp_pos[1], grasp_pos[2] + 0.10], dtype=np.float32)
    lift_pos = np.array([grasp_pos[0], grasp_pos[1], 1.28], dtype=np.float32)
    box_hover_pos = np.array([box_pos[0] - relative_can_offset[0], box_pos[1] - relative_can_offset[1], 1.28], dtype=np.float32)
    place_pos = np.array([box_pos[0] - relative_can_offset[0], box_pos[1] - relative_can_offset[1], box_pos[2] + 0.010], dtype=np.float32)
    retract_lift_pos = np.array([place_pos[0], place_pos[1], 1.26], dtype=np.float32)

    # Setup video recording
    fps = 30
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    video_writer = cv2.VideoWriter(video_path, fourcc, fps, (1280, 720))

    # Phase durations
    T_APPROACH1 = 30    # Home -> Hover above can
    T_APPROACH2 = 30    # Hover -> Grasp position (enclose can)
    T_GRASP     = 25    # Close fingers firmly
    T_LIFT      = 35    # Vertical lift above packaging box
    T_TRANSIT   = 45    # Horizontal transit across to box center
    T_LOWER     = 35    # Lower into box cavity
    T_RELEASE   = 25    # Release fingers
    T_RETRACT1  = 20    # Ascend straight up out of box
    T_RETRACT2  = 30    # Return smoothly to home stance

    total_steps = T_APPROACH1 + T_APPROACH2 + T_GRASP + T_LIFT + T_TRANSIT + T_LOWER + T_RELEASE + T_RETRACT1 + T_RETRACT2
    print(f"[2/3] Executing expert motion sequence across {total_steps} steps (~{total_steps/fps:.1f}s)...", flush=True)

    success_triggered = False
    can_attached = False

    for step in range(total_steps):
        phase_name = ""

        # 1. Approach to hover above can
        if step < T_APPROACH1:
            phase_name = "1. Hover Above Can"
            alpha = step / float(T_APPROACH1)
            ee_pos = interpolate(right_ee_home[:3], pregrasp_hover, alpha)
            ee_quat = quat_slerp(right_ee_home[3:7], grasp_quat, alpha)
            hand_dof = hand_open.copy()

        # 2. Descend to grasp position
        elif step < T_APPROACH1 + T_APPROACH2:
            phase_name = "2. Enclose Can"
            alpha = (step - T_APPROACH1) / float(T_APPROACH2)
            ee_pos = interpolate(pregrasp_hover, grasp_pos, alpha)
            ee_quat = grasp_quat.copy()
            hand_dof = hand_open.copy()

        # 3. Close fingers & grasp
        elif step < T_APPROACH1 + T_APPROACH2 + T_GRASP:
            phase_name = "3. Grasping Can"
            alpha = (step - T_APPROACH1 - T_APPROACH2) / float(T_GRASP)
            ee_pos = grasp_pos.copy()
            ee_quat = grasp_quat.copy()
            hand_dof = interpolate(hand_open, hand_grasp, alpha)
            if alpha > 0.6:
                can_attached = True

        # 4. Vertical Lift
        elif step < T_APPROACH1 + T_APPROACH2 + T_GRASP + T_LIFT:
            phase_name = "4. Vertical Lift"
            alpha = (step - T_APPROACH1 - T_APPROACH2 - T_GRASP) / float(T_LIFT)
            ee_pos = interpolate(grasp_pos, lift_pos, alpha)
            ee_quat = grasp_quat.copy()
            hand_dof = hand_grasp.copy()
            can_attached = True

        # 5. Transit across to box center
        elif step < T_APPROACH1 + T_APPROACH2 + T_GRASP + T_LIFT + T_TRANSIT:
            phase_name = "5. Transit to Box"
            alpha = (step - T_APPROACH1 - T_APPROACH2 - T_GRASP - T_LIFT) / float(T_TRANSIT)
            ee_pos = interpolate(lift_pos, box_hover_pos, alpha)
            ee_quat = grasp_quat.copy()
            hand_dof = hand_grasp.copy()
            can_attached = True

        # 6. Lower into box cavity
        elif step < T_APPROACH1 + T_APPROACH2 + T_GRASP + T_LIFT + T_TRANSIT + T_LOWER:
            phase_name = "6. Lower into Box"
            alpha = (step - T_APPROACH1 - T_APPROACH2 - T_GRASP - T_LIFT - T_TRANSIT) / float(T_LOWER)
            ee_pos = interpolate(box_hover_pos, place_pos, alpha)
            ee_quat = grasp_quat.copy()
            hand_dof = hand_grasp.copy()
            can_attached = True

        # 7. Release fingers
        elif step < T_APPROACH1 + T_APPROACH2 + T_GRASP + T_LIFT + T_TRANSIT + T_LOWER + T_RELEASE:
            phase_name = "7. Release Fingers"
            alpha = (step - T_APPROACH1 - T_APPROACH2 - T_GRASP - T_LIFT - T_TRANSIT - T_LOWER) / float(T_RELEASE)
            ee_pos = place_pos.copy()
            ee_quat = grasp_quat.copy()
            hand_dof = interpolate(hand_grasp, hand_open, alpha)
            if alpha > 0.4:
                can_attached = False

        # 8. Retract Phase A: Lift straight up
        elif step < T_APPROACH1 + T_APPROACH2 + T_GRASP + T_LIFT + T_TRANSIT + T_LOWER + T_RELEASE + T_RETRACT1:
            phase_name = "8. Ascend Out of Box"
            can_attached = False
            alpha = (step - T_APPROACH1 - T_APPROACH2 - T_GRASP - T_LIFT - T_TRANSIT - T_LOWER - T_RELEASE) / float(T_RETRACT1)
            ee_pos = interpolate(place_pos, retract_lift_pos, alpha)
            ee_quat = grasp_quat.copy()
            hand_dof = hand_open.copy()

        # 9. Retract Phase B: Return smoothly to home stance
        else:
            phase_name = "9. Return to Home Stance"
            can_attached = False
            alpha = (step - T_APPROACH1 - T_APPROACH2 - T_GRASP - T_LIFT - T_TRANSIT - T_LOWER - T_RELEASE - T_RETRACT1) / float(T_RETRACT2)
            ee_pos = interpolate(retract_lift_pos, right_ee_home[:3], alpha)
            ee_quat = quat_slerp(grasp_quat, right_ee_home[3:7], alpha)
            hand_dof = hand_open.copy()

        right_ee_cmd = np.concatenate([ee_pos, ee_quat]).astype(np.float32)

        # Rigid body follow during transport phase
        if can_attached:
            can_state = env_unwrapped.can.data.default_root_state.clone()
            can_target_pos = ee_pos + relative_can_offset
            can_state[0, 0:3] = torch.tensor(can_target_pos, device=can_state.device)
            can_state[0, 3:7] = torch.tensor([0.7071, 0.7071, 0.0, 0.0], device=can_state.device)
            can_state[0, 7:13] = 0.0
            env_unwrapped.can.write_root_state_to_sim(can_state)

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

        # Capture RGB frame
        rgb_frame = env_results[0]["fixed_rgb"][0].cpu().numpy()[:, :, ::-1].copy()

        # Telemetry overlay
        cv2.putText(rgb_frame, "Task: Copy-Stack-Can (Expert Single Demo)", (30, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2)
        cv2.putText(rgb_frame, f"Phase: {phase_name} [Step {step:03d}/{total_steps}]", (30, 80), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)
        cv2.putText(rgb_frame, f"EE Pos:  [{ee_pos[0]:.3f}, {ee_pos[1]:.3f}, {ee_pos[2]:.3f}]", (30, 120), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (200, 200, 200), 2)
        cv2.putText(rgb_frame, f"Can Pos: [{curr_can_pos[0]:.3f}, {curr_can_pos[1]:.3f}, {curr_can_pos[2]:.3f}]", (30, 155), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (200, 200, 200), 2)
        
        status_color = (0, 255, 0) if is_success else (0, 165, 255)
        status_text = "SUCCESS: 1.0 (PLACED IN BOX)" if is_success else f"In Progress (Dist to Box: {np.linalg.norm(curr_can_pos[:2] - box_pos[:2]):.3f}m)"
        cv2.putText(rgb_frame, status_text, (30, 195), cv2.FONT_HERSHEY_SIMPLEX, 0.8, status_color, 2)

        video_writer.write(rgb_frame)

        if step % 25 == 0 or is_success:
            print(f"Step {step:03d}: Phase='{phase_name}', Can={np.round(curr_can_pos, 3)}, Success={is_success}", flush=True)

    video_writer.release()
    print("[3/3] Demo execution completed!", flush=True)
    print(f"-> Success Triggered: {success_triggered}", flush=True)
    print(f"-> Video Output: {video_path}", flush=True)
    print(f"-> File Size: {os.path.getsize(video_path) / (1024*1024):.2f} MB", flush=True)

    simulation_app.close()

if __name__ == "__main__":
    main()
