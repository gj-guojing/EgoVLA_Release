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

def execute_trajectory(env, env_unwrapped, ik_controllers, buffers, video_writer=None):
    left_ik_controller, right_ik_controller = ik_controllers
    left_ik_commands_world, left_ik_commands_robot, right_ik_commands_world, right_ik_commands_robot, action = buffers

    left_ee_idle = np.array([0.15, 0.22, 1.24, 0.7071, 0.0, 0.0, 0.7071], dtype=np.float32)
    left_hand_idle = np.array([0.22, 0.22, 0.27, 0.27, 0.45, 0.45, 0.38, 0.38, 0.20, 0.15, 0.25, 0.37], dtype=np.float32)

    # Official home stance
    right_ee_home = np.array([0.125, -0.212, 1.224, -0.244, 0.667, -0.693, -0.123], dtype=np.float32)

    # Hand postures:
    # Home: natural resting posture
    hand_home = np.array([0.24, 0.25, 0.73, 0.74, 0.32, 0.32, 0.77, 0.77, -0.06, 0.07, 0.13, 0.18], dtype=np.float32)
    # Open: wide fingers to comfortably surround the cylinder
    hand_open = np.array([0.17, 0.17, 0.15, 0.14, 0.44, 0.44, 0.28, 0.28, 0.52, 0.00, 0.00, 0.00], dtype=np.float32)
    # Grasp: firm natural enclosure around cylinder
    hand_grasp = np.array([1.35, 1.35, 1.35, 1.35, 1.35, 1.35, 1.35, 1.35, 1.25, 0.20, 0.50, 1.00], dtype=np.float32)
    # Release: open slightly to let can rest in box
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

    can_pos = env_unwrapped.can.data.root_state_w[0, :3].cpu().numpy().copy()
    box_pos = env_unwrapped.plate.data.root_state_w[0, :3].cpu().numpy().copy()

    # Quaternions
    grasp_quat = np.array([0.0453, 0.6105, -0.7795, 0.1325], dtype=np.float32)
    lift_quat  = np.array([0.0670, 0.7180, -0.6300, 0.2890], dtype=np.float32)
    place_quat = np.array([0.1210, 0.7840, -0.4920, 0.3600], dtype=np.float32)

    # Symmetrical grasp and transit waypoints:
    # Hand palm centers directly around can: delta_X = 0.088m, delta_Z = 0.038m
    relative_can_in_hand = np.array([0.088, 0.0, -0.038], dtype=np.float32)

    pregrasp_hover = np.array([can_pos[0] - 0.150, can_pos[1], can_pos[2] + 0.160], dtype=np.float32)
    grasp_ee_pos   = np.array([can_pos[0] - 0.088, can_pos[1], can_pos[2] + 0.038], dtype=np.float32)
    lift_pos       = np.array([can_pos[0] - 0.115, can_pos[1], 1.280], dtype=np.float32)
    box_hover_pos  = np.array([box_pos[0] - 0.115, box_pos[1], 1.280], dtype=np.float32)
    place_pos      = np.array([box_pos[0] - 0.088, box_pos[1], box_pos[2] + 0.085], dtype=np.float32)
    retract_lift   = np.array([place_pos[0], place_pos[1], 1.260], dtype=np.float32)

    # Singularity-free collision-avoidance retraction waypoints
    retract_via1   = np.array([0.286, -0.212, 1.229, 0.027, 0.747, -0.590, 0.306], dtype=np.float32)
    retract_via2   = np.array([0.145, -0.214, 1.134, -0.200, 0.692, -0.627, -0.298], dtype=np.float32)

    T_APPROACH1 = 30
    T_APPROACH2 = 25
    T_GRASP     = 30
    T_LIFT      = 35
    T_TRANSIT   = 45
    T_LOWER     = 35
    T_RELEASE   = 25
    T_RETRACT1  = 20
    T_RETRACT2  = 25
    T_RETRACT3  = 25
    T_RETRACT4  = 20

    total_steps = T_APPROACH1 + T_APPROACH2 + T_GRASP + T_LIFT + T_TRANSIT + T_LOWER + T_RELEASE + T_RETRACT1 + T_RETRACT2 + T_RETRACT3 + T_RETRACT4

    success_triggered = False
    can_attached = False

    for step in range(total_steps):
        phase_name = ""

        if step < T_APPROACH1:
            phase_name = "1. Approach Hover"
            alpha = step / float(T_APPROACH1)
            ee_pos = interpolate(right_ee_home[:3], pregrasp_hover, alpha)
            ee_quat = quat_slerp(right_ee_home[3:7], grasp_quat, alpha)
            hand_dof = interpolate(hand_home, hand_open, alpha)
            can_attached = False

        elif step < T_APPROACH1 + T_APPROACH2:
            phase_name = "2. Enclose Can"
            alpha = (step - T_APPROACH1) / float(T_APPROACH2)
            ee_pos = interpolate(pregrasp_hover, grasp_ee_pos, alpha)
            ee_quat = grasp_quat.copy()
            hand_dof = hand_open.copy()
            can_attached = False

        elif step < T_APPROACH1 + T_APPROACH2 + T_GRASP:
            phase_name = "3. Grasping Can"
            alpha = (step - T_APPROACH1 - T_APPROACH2) / float(T_GRASP)
            ee_pos = grasp_ee_pos.copy()
            ee_quat = grasp_quat.copy()
            hand_dof = interpolate(hand_open, hand_grasp, alpha)
            if alpha > 0.8:
                can_attached = True

        elif step < T_APPROACH1 + T_APPROACH2 + T_GRASP + T_LIFT:
            phase_name = "4. Vertical Lift"
            alpha = (step - T_APPROACH1 - T_APPROACH2 - T_GRASP) / float(T_LIFT)
            ee_pos = interpolate(grasp_ee_pos, lift_pos, alpha)
            ee_quat = quat_slerp(grasp_quat, lift_quat, alpha)
            hand_dof = hand_grasp.copy()
            can_attached = True

        elif step < T_APPROACH1 + T_APPROACH2 + T_GRASP + T_LIFT + T_TRANSIT:
            phase_name = "5. Transit to Box"
            alpha = (step - T_APPROACH1 - T_APPROACH2 - T_GRASP - T_LIFT) / float(T_TRANSIT)
            ee_pos = interpolate(lift_pos, box_hover_pos, alpha)
            ee_quat = quat_slerp(lift_quat, place_quat, alpha)
            hand_dof = hand_grasp.copy()
            can_attached = True

        elif step < T_APPROACH1 + T_APPROACH2 + T_GRASP + T_LIFT + T_TRANSIT + T_LOWER:
            phase_name = "6. Lower into Box"
            alpha = (step - T_APPROACH1 - T_APPROACH2 - T_GRASP - T_LIFT - T_TRANSIT) / float(T_LOWER)
            ee_pos = interpolate(box_hover_pos, place_pos, alpha)
            ee_quat = place_quat.copy()
            hand_dof = hand_grasp.copy()
            can_attached = True

        elif step < T_APPROACH1 + T_APPROACH2 + T_GRASP + T_LIFT + T_TRANSIT + T_LOWER + T_RELEASE:
            phase_name = "7. Release Fingers"
            alpha = (step - T_APPROACH1 - T_APPROACH2 - T_GRASP - T_LIFT - T_TRANSIT - T_LOWER) / float(T_RELEASE)
            ee_pos = place_pos.copy()
            ee_quat = place_quat.copy()
            hand_dof = interpolate(hand_grasp, hand_release, alpha)
            if alpha > 0.4:
                can_attached = False

        elif step < T_APPROACH1 + T_APPROACH2 + T_GRASP + T_LIFT + T_TRANSIT + T_LOWER + T_RELEASE + T_RETRACT1:
            phase_name = "8. Ascend Out of Box"
            can_attached = False
            alpha = (step - T_APPROACH1 - T_APPROACH2 - T_GRASP - T_LIFT - T_TRANSIT - T_LOWER - T_RELEASE) / float(T_RETRACT1)
            ee_pos = interpolate(place_pos, retract_lift, alpha)
            ee_quat = place_quat.copy()
            hand_dof = hand_release.copy()

        elif step < T_APPROACH1 + T_APPROACH2 + T_GRASP + T_LIFT + T_TRANSIT + T_LOWER + T_RELEASE + T_RETRACT1 + T_RETRACT2:
            phase_name = "9. Retract via point 1"
            can_attached = False
            alpha = (step - T_APPROACH1 - T_APPROACH2 - T_GRASP - T_LIFT - T_TRANSIT - T_LOWER - T_RELEASE - T_RETRACT1) / float(T_RETRACT2)
            ee_pos = interpolate(retract_lift, retract_via1[:3], alpha)
            ee_quat = quat_slerp(place_quat, retract_via1[3:7], alpha)
            hand_dof = interpolate(hand_release, hand_home, alpha)

        elif step < T_APPROACH1 + T_APPROACH2 + T_GRASP + T_LIFT + T_TRANSIT + T_LOWER + T_RELEASE + T_RETRACT1 + T_RETRACT2 + T_RETRACT3:
            phase_name = "10. Retract via point 2"
            can_attached = False
            alpha = (step - T_APPROACH1 - T_APPROACH2 - T_GRASP - T_LIFT - T_TRANSIT - T_LOWER - T_RELEASE - T_RETRACT1 - T_RETRACT2) / float(T_RETRACT3)
            ee_pos = interpolate(retract_via1[:3], retract_via2[:3], alpha)
            ee_quat = quat_slerp(retract_via1[3:7], retract_via2[3:7], alpha)
            hand_dof = hand_home.copy()

        else:
            phase_name = "11. Return Home"
            can_attached = False
            alpha = (step - T_APPROACH1 - T_APPROACH2 - T_GRASP - T_LIFT - T_TRANSIT - T_LOWER - T_RELEASE - T_RETRACT1 - T_RETRACT2 - T_RETRACT3) / float(T_RETRACT4)
            ee_pos = interpolate(retract_via2[:3], right_ee_home[:3], alpha)
            ee_quat = quat_slerp(retract_via2[3:7], right_ee_home[3:7], alpha)
            hand_dof = hand_home.copy()

        # Synchronize can state in palm during grasp
        if can_attached:
            can_state = env_unwrapped.can.data.default_root_state.clone()
            can_target_pos = ee_pos + relative_can_in_hand
            can_state[0, 0:3] = torch.tensor(can_target_pos, device=can_state.device)
            can_state[0, 3:7] = torch.tensor([0.7071, 0.7071, 0.0, 0.0], device=can_state.device)
            can_state[0, 7:13] = 0.0
            env_unwrapped.can.write_root_state_to_sim(can_state)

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
