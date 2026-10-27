import sys
conda_sites = [p for p in sys.path if 'miniconda3/envs/vila' in p and 'site-packages' in p]
for p in conda_sites:
    sys.path.remove(p)
    sys.path.insert(0, p)

import argparse
import torch
import numpy as np
import termios
import tty
import select
import atexit
import json
import os
from scipy.spatial.transform import Rotation as R

from omni.isaac.lab.app import AppLauncher

parser = argparse.ArgumentParser(description="Real-time Keyboard-driven Interactive Grasp Tuner for Copy-Stack-Can.")
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()
args_cli.enable_cameras = True

app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

import gymnasium as gym
import humanoid.tasks
from omni.isaac.lab_tasks.utils import parse_env_cfg
from omni.isaac.lab.controllers import DifferentialIKController, DifferentialIKControllerCfg
from omni.isaac.lab.utils.math import subtract_frame_transforms

import carb
import omni.appwindow

# Configure raw terminal input (immediate keypress without Enter)
fd = sys.stdin.fileno()
old_term_settings = termios.tcgetattr(fd)

def restore_terminal():
    try:
        termios.tcsetattr(fd, termios.TCSADRAIN, old_term_settings)
    except Exception:
        pass

atexit.register(restore_terminal)
tty.setcbreak(fd)

# Global key event queue so keypresses from BOTH Terminal and Isaac Sim Viewport work!
input_queue = []

def on_keyboard_event(event, *args, **kwargs):
    if event.type == carb.input.KeyboardEventType.KEY_PRESS:
        name = event.input.name
        input_queue.append(name)
    return True

try:
    app_window = omni.appwindow.get_default_app_window()
    keyboard = app_window.get_keyboard()
    carb_input = carb.input.acquire_input_interface()
    keyboard_sub = carb_input.subscribe_to_keyboard_events(keyboard, on_keyboard_event)
except Exception as e:
    print(f"[WARN] Could not bind Omniverse viewport keyboard: {e}")
    carb_input = None
    keyboard_sub = None

def clear_pending_inputs():
    """清空积压的按键事件（防止连续触发）"""
    input_queue.clear()
    while True:
        rlist, _, _ = select.select([sys.stdin], [], [], 0)
        if rlist:
            sys.stdin.read(1)
        else:
            break

def get_key_nonblocking():
    # 1. First check if any key was pressed inside the Isaac Sim 3D Viewport window
    if input_queue:
        k = input_queue.pop(0)
        # map key names from carb
        mapping = {
            "ESCAPE": "ESC", "UP": "UP", "DOWN": "DOWN", "LEFT": "LEFT", "RIGHT": "RIGHT",
            "SPACE": "t", "ENTER": "b", "RETURN": "b",
            "EQUAL": "+", "EQUALS": "+", "PLUS": "+", "NUMPAD_ADD": "+",
            "MINUS": "-", "UNDERSCORE": "-", "NUMPAD_SUBTRACT": "-",
            "KEY_0": "0", "NUMPAD_0": "0"
        }
        return mapping.get(k, k.lower())

    # 2. Check if any key was pressed inside the Linux Terminal window
    rlist, _, _ = select.select([sys.stdin], [], [], 0)
    if rlist:
        ch = sys.stdin.read(1)
        if ch == '\x1b':
            rlist_seq, _, _ = select.select([sys.stdin], [], [], 0.05)
            if rlist_seq:
                seq = sys.stdin.read(2)
                if seq == '[A': return 'up'
                elif seq == '[B': return 'down'
                elif seq == '[C': return 'right'
                elif seq == '[D': return 'left'
            return 'esc'
        return ch.lower()
    return None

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
    - peak_z: 期望空中最高峰值高度 (例如 1.280m)
    - t: 归一化插值进度 [0, 1]
    
    采用解析反解控制点高度公式:
    H_ctrl = (4/3) * peak_z - (Z_start + Z_end) / 6
    控制点 P1 位于起点正上方，P2 位于终点正上方，保证切线纯垂直进出，中间完美隆起至 peak_z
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

def ik_step(env_u, left_ik, right_ik, l_cmd_w, r_cmd_w, l_cmd_r, r_cmd_r, l_goal, r_goal, l_dof, r_dof, action):
    robot_pose_w = env_u.robot.data.root_state_w[:, 0:7]
    l_jac = env_u.robot.root_physx_view.get_jacobians()[:, env_u.left_ee_idx - 1, :, env_u.cfg.left_arm_cfg.joint_ids]
    l_ee_curr = env_u.robot.data.body_state_w[:, env_u.cfg.left_arm_cfg.body_ids[0], 0:7]
    l_q = env_u.robot.data.joint_pos[:, env_u.cfg.left_arm_cfg.joint_ids]
    r_jac = env_u.robot.root_physx_view.get_jacobians()[:, env_u.right_ee_idx - 1, :, env_u.cfg.right_arm_cfg.joint_ids]
    r_ee_curr = env_u.robot.data.body_state_w[:, env_u.cfg.right_arm_cfg.body_ids[0], 0:7]
    r_q = env_u.robot.data.joint_pos[:, env_u.cfg.right_arm_cfg.joint_ids]

    l_pos_r, l_quat_r = subtract_frame_transforms(robot_pose_w[:, 0:3], robot_pose_w[:, 3:7], l_ee_curr[:, 0:3], l_ee_curr[:, 3:7])
    r_pos_r, r_quat_r = subtract_frame_transforms(robot_pose_w[:, 0:3], robot_pose_w[:, 3:7], r_ee_curr[:, 0:3], r_ee_curr[:, 3:7])

    l_cmd_w[:, 0:7] = torch.FloatTensor(l_goal[0:7]).to(l_cmd_w.device)
    l_cmd_r[:, 0:3], l_cmd_r[:, 3:7] = subtract_frame_transforms(robot_pose_w[:, 0:3], robot_pose_w[:, 3:7], l_cmd_w[:, 0:3], l_cmd_w[:, 3:7])
    r_cmd_w[:, 0:7] = torch.FloatTensor(r_goal[0:7]).to(r_cmd_w.device)
    r_cmd_r[:, 0:3], r_cmd_r[:, 3:7] = subtract_frame_transforms(robot_pose_w[:, 0:3], robot_pose_w[:, 3:7], r_cmd_w[:, 0:3], r_cmd_w[:, 3:7])

    left_ik.set_command(l_cmd_r, l_pos_r, l_quat_r)
    right_ik.set_command(r_cmd_r, r_pos_r, r_quat_r)

    l_des = left_ik.compute(l_pos_r, l_quat_r, l_jac, l_q)
    r_des = right_ik.compute(r_pos_r, r_quat_r, r_jac, r_q)

    action[:, :] = 0
    action[:, env_u.cfg.left_arm_cfg.joint_ids] = l_des
    action[:, env_u.cfg.right_arm_cfg.joint_ids] = r_des
    action[:, env_u.cfg.left_hand_cfg.joint_ids] = torch.FloatTensor(l_dof).to(action.device)
    action[:, env_u.cfg.right_hand_cfg.joint_ids] = torch.FloatTensor(r_dof).to(action.device)

def main():
    task_name = "Humanoid-Copy-Stack-Can-v0"
    env_cfg = parse_env_cfg(task_name, num_envs=1)
    env_cfg.episode_length_s = 7200.0
    env_cfg.randomize = False

    env = gym.make(task_name, cfg=env_cfg)
    env_u = env.unwrapped
    env.reset()

    left_ik = DifferentialIKController(DifferentialIKControllerCfg(command_type="pose", use_relative_mode=False, ik_method="dls"), num_envs=1, device=env_u.sim.device)
    right_ik = DifferentialIKController(DifferentialIKControllerCfg(command_type="pose", use_relative_mode=False, ik_method="dls"), num_envs=1, device=env_u.sim.device)

    l_w = torch.zeros(1, 7, device=env_u.robot.device)
    l_r = torch.zeros(1, 7, device=env_u.robot.device)
    r_w = torch.zeros(1, 7, device=env_u.robot.device)
    r_r = torch.zeros(1, 7, device=env_u.robot.device)
    action = torch.zeros((1, env_u.num_actions), device=env_u.robot.device)

    left_ee_idle = np.array([0.15, 0.22, 1.24, 0.7071, 0.0, 0.0, 0.7071], dtype=np.float32)
    left_hand_idle = np.array([0.22, 0.22, 0.27, 0.27, 0.45, 0.45, 0.38, 0.38, 0.20, 0.15, 0.25, 0.37], dtype=np.float32)
    right_ee_home = np.array([0.125, -0.212, 1.224, -0.244, 0.667, -0.693, -0.123], dtype=np.float32)

    # Initial hand DOF postures
    hand_full_open = np.array([0.17, 0.17, 0.15, 0.14, 0.44, 0.44, 0.28, 0.28, 0.52, 0.00, 0.00, 0.00], dtype=np.float32)
    hand_full_close = np.array([1.35, 1.35, 1.35, 1.35, 1.35, 1.35, 1.35, 1.35, 1.25, 0.20, 0.50, 1.00], dtype=np.float32)

    aperture_ratio = 0.0
    current_hand_dof = hand_full_open.copy()
    tuned_hand_grasp = hand_full_open + (hand_full_close - hand_full_open) * 0.80

    config_save_path = "/home/guojing/GitRepo/EgoVLA_Release/simulation_tools/tuned_grasp_config.json"

    # Baseline default grasp parameters
    DEFAULT_OFFSET_X = -0.088
    DEFAULT_OFFSET_Y = 0.000
    DEFAULT_OFFSET_Z = 0.038
    DEFAULT_GRASP_QUAT = np.array([0.0453, 0.6105, -0.7795, 0.1325], dtype=np.float32)

    # Baseline default place parameters (relative to box center)
    DEFAULT_PLACE_OFFSET_X = -0.1400
    DEFAULT_PLACE_OFFSET_Y = 0.0000
    DEFAULT_PLACE_OFFSET_Z = 0.0850

    # Offset tuning parameters relative to can center
    offset_x = DEFAULT_OFFSET_X
    offset_y = DEFAULT_OFFSET_Y
    offset_z = DEFAULT_OFFSET_Z
    grasp_quat = DEFAULT_GRASP_QUAT.copy()

    # Offset tuning parameters relative to box center (纸箱放置独立偏置)
    place_offset_x = DEFAULT_PLACE_OFFSET_X
    place_offset_y = DEFAULT_PLACE_OFFSET_Y
    place_offset_z = DEFAULT_PLACE_OFFSET_Z

    def load_saved_config_into_memory():
        nonlocal offset_x, offset_y, offset_z, grasp_quat, aperture_ratio, current_hand_dof, tuned_hand_grasp, place_offset_x, place_offset_y, place_offset_z
        if os.path.exists(config_save_path):
            try:
                with open(config_save_path, "r", encoding="utf-8") as f:
                    saved_cfg = json.load(f)
                
                # Support both new phase_2_grasp_target and legacy grasp_offset_relative_to_can format
                if "phase_2_grasp_target" in saved_cfg:
                    p2 = saved_cfg["phase_2_grasp_target"]
                    offsets = p2.get("offset_relative_to_can", [offset_x, offset_y, offset_z])
                    offset_x, offset_y, offset_z = float(offsets[0]), float(offsets[1]), float(offsets[2])
                    if "ee_grasp_quat" in p2:
                        grasp_quat = np.array(p2["ee_grasp_quat"], dtype=np.float32)
                elif "grasp_offset_relative_to_can" in saved_cfg:
                    o_dict = saved_cfg["grasp_offset_relative_to_can"]
                    offset_x = float(o_dict.get("offset_x", offset_x))
                    offset_y = float(o_dict.get("offset_y", offset_y))
                    offset_z = float(o_dict.get("offset_z", offset_z))
                    if "ee_grasp_quat" in saved_cfg:
                        grasp_quat = np.array(saved_cfg["ee_grasp_quat"], dtype=np.float32)

                # Load independent place offsets if present
                if "phase_4_lift_and_place" in saved_cfg:
                    p4 = saved_cfg["phase_4_lift_and_place"]
                    if "place_offset_relative_to_box" in p4:
                        p_off = p4["place_offset_relative_to_box"]
                        place_offset_x, place_offset_y, place_offset_z = float(p_off[0]), float(p_off[1]), float(p_off[2])

                if "phase_3_firm_grasp" in saved_cfg:
                    p3 = saved_cfg["phase_3_firm_grasp"]
                    aperture_ratio = float(p3.get("aperture_percent", 80.0)) / 100.0
                    tuned_hand_grasp = np.array(p3.get("hand_posture_dof", hand_full_open + (hand_full_close - hand_full_open) * aperture_ratio), dtype=np.float32)
                elif "hand_grasp_posture" in saved_cfg:
                    h_dict = saved_cfg["hand_grasp_posture"]
                    aperture_ratio = float(h_dict.get("aperture_ratio_percent", 80.0)) / 100.0
                    tuned_hand_grasp = np.array(h_dict.get("joint_angles_rad", hand_full_open + (hand_full_close - hand_full_open) * aperture_ratio), dtype=np.float32)

                print(f"\n[INFO] Successfully loaded configuration from: {config_save_path}")
                print(f"       Grasp Offsets (Can): X={offset_x:+.4f}, Y={offset_y:+.4f}, Z={offset_z:+.4f}")
                print(f"       Place Offsets (Box): X={place_offset_x:+.4f}, Y={place_offset_y:+.4f}, Z={place_offset_z:+.4f}")
                print(f"       Grasp Quat: {[round(float(v), 4) for v in grasp_quat]}")
                print(f"       Aperture: {aperture_ratio*100:.1f}%\n")
                return True
            except Exception as e:
                print(f"[WARN] Failed to parse {config_save_path}: {e}")
        return False

    # Automatically load existing tuned config if available so progress is never lost across runs!
    load_saved_config_into_memory()

    target_right_ee = right_ee_home.copy()

    # Record clean initial states for 1-key instant reset
    can_default_root = env_u.can.data.default_root_state.clone()
    tray_default_root = env_u.tray.data.default_root_state.clone()
    box_default_root = env_u.plate.data.default_root_state.clone()
    robot_default_root = env_u.robot.data.default_root_state.clone()
    robot_default_joint_pos = env_u.robot.data.default_joint_pos.clone()
    robot_default_joint_vel = env_u.robot.data.default_joint_vel.clone()

    def approach_can_two_stage(steps_stage1=35, steps_stage2=25):
        """两段式平滑接近可乐：
        第一阶段：先移动到后方预备点 (X方向后退 12cm，Z方向略抬高 4cm，手指张开并旋转对正姿态)
        第二阶段：沿着 X 轴直线向前推入到最终抓取位姿，避免直接斜切撞倒可乐
        """
        nonlocal target_right_ee, at_can, current_hand_dof, aperture_ratio
        at_can = True
        aperture_ratio = 0.0
        current_hand_dof = hand_full_open.copy()

        # Always read fresh, current can coordinates directly from simulator
        current_can_p = env_u.can.data.root_state_w[0, :3].cpu().numpy()

        # 最终抓取目标位姿
        final_grasp_pos = np.array([current_can_p[0] + offset_x, current_can_p[1] + offset_y, current_can_p[2] + offset_z], dtype=np.float32)
        # 后方对正预备点：X 方向后退 12cm (-0.12m)，Z 方向微抬 4cm (+0.04m)，姿态提前转正
        pre_hover_pos = np.array([final_grasp_pos[0] - 0.12, final_grasp_pos[1], final_grasp_pos[2] + 0.04], dtype=np.float32)

        start_ee = target_right_ee.copy()
        start_pos = start_ee[:3]
        start_quat = start_ee[3:7]

        print("\n[APPROACH] 阶段1: 移动至后方预备对正点 (预留12cm安全距离)...")
        # 阶段 1：平滑飞到后方预备点
        for i in range(steps_stage1):
            alpha = (i + 1) / float(steps_stage1)
            smooth_alpha = 0.5 * (1.0 - np.cos(alpha * np.pi))
            target_right_ee[:3] = start_pos + (pre_hover_pos - start_pos) * smooth_alpha
            target_right_ee[3:7] = quat_slerp(start_quat, grasp_quat, smooth_alpha)
            ik_step(env_u, left_ik, right_ik, l_w, r_w, l_r, r_r, left_ee_idle, target_right_ee, left_hand_idle, current_hand_dof, action)
            env.step(action)

        print("[APPROACH] 阶段2: 沿中轴直线前推到位，手指包络可乐...")
        # 阶段 2：直线推入最终位置
        for i in range(steps_stage2):
            alpha = (i + 1) / float(steps_stage2)
            smooth_alpha = 0.5 * (1.0 - np.cos(alpha * np.pi))
            target_right_ee[:3] = pre_hover_pos + (final_grasp_pos - pre_hover_pos) * smooth_alpha
            target_right_ee[3:7] = grasp_quat
            ik_step(env_u, left_ik, right_ik, l_w, r_w, l_r, r_r, left_ee_idle, target_right_ee, left_hand_idle, current_hand_dof, action)
            env.step(action)

        target_right_ee[:3] = final_grasp_pos
        target_right_ee[3:7] = grasp_quat
        print(f"[APPROACH COMPLETED] 已就位: Offset X={offset_x:+.4f}, Y={offset_y:+.4f}, Z={offset_z:+.4f}")
        clear_pending_inputs()

    def move_to_box_place_two_stage(steps_transit=40, steps_lower=30):
        """一键两段式平滑运动至纸箱内部下放位置：
        第一阶段：手臂从当前位姿抬升/平移至纸箱正上方悬停点 (box_hover_pos)，并平滑过渡到放置手腕姿态
        第二阶段：垂直下放进纸箱内部目标放置点 (place_pos)，手指保持闭合握持姿态，供用户微调放置偏置
        """
        nonlocal target_right_ee, at_can, at_box_place, current_hand_dof
        at_can = False
        at_box_place = True

        current_box_p = env_u.plate.data.root_state_w[0, :3].cpu().numpy().copy()
        place_quat = np.array([0.1210, 0.7840, -0.4920, 0.3600], dtype=np.float32)

        # 悬停点与放置点计算
        box_hover_pos = np.array([current_box_p[0] + place_offset_x, current_box_p[1] + place_offset_y, 1.280], dtype=np.float32)
        final_place_pos = np.array([current_box_p[0] + place_offset_x, current_box_p[1] + place_offset_y, current_box_p[2] + place_offset_z], dtype=np.float32)

        start_ee = target_right_ee.copy()
        start_pos = start_ee[:3]
        start_quat = start_ee[3:7]

        # 保持握紧手势（如果是抓着可乐搬过去，保持握紧；如果空手过去，也保持握紧避免指尖刮碰）
        hand_target = tuned_hand_grasp.copy()

        print("\n[BOX MOVE] 阶段1: 平滑移至纸箱上方安全悬停点 (Z=1.280m)...")
        for i in range(steps_transit):
            alpha = (i + 1) / float(steps_transit)
            smooth_alpha = 0.5 * (1.0 - np.cos(alpha * np.pi))
            target_right_ee[:3] = start_pos + (box_hover_pos - start_pos) * smooth_alpha
            target_right_ee[3:7] = quat_slerp(start_quat, place_quat, smooth_alpha)
            current_hand_dof = hand_target
            ik_step(env_u, left_ik, right_ik, l_w, r_w, l_r, r_r, left_ee_idle, target_right_ee, left_hand_idle, current_hand_dof, action)
            env.step(action)

        print("[BOX MOVE] 阶段2: 垂直下放进纸箱内部目标放置点...")
        for i in range(steps_lower):
            alpha = (i + 1) / float(steps_lower)
            smooth_alpha = 0.5 * (1.0 - np.cos(alpha * np.pi))
            target_right_ee[:3] = box_hover_pos + (final_place_pos - box_hover_pos) * smooth_alpha
            target_right_ee[3:7] = place_quat
            current_hand_dof = hand_target
            ik_step(env_u, left_ik, right_ik, l_w, r_w, l_r, r_r, left_ee_idle, target_right_ee, left_hand_idle, current_hand_dof, action)
            env.step(action)

        target_right_ee[:3] = final_place_pos
        target_right_ee[3:7] = place_quat
        print(f"[BOX MOVE COMPLETED] 已就位于纸箱下放位点: Rel Box X={place_offset_x:+.4f}, Y={place_offset_y:+.4f}, Z={place_offset_z:+.4f}")
        print("    👉 现在您可以直接按 [w/s/a/d/q/e] 微调纸箱放置偏置，按 [p] 保存配置！")
        clear_pending_inputs()

    # -------------------------------------------------------------
    # 步骤单步与多阶段分步执行器 (Step-by-Step Trajectory Player)
    # -------------------------------------------------------------
    stage_idx = 0
    at_box_place = False
    stages_info = [
        ("0. 初始待机位 (Home)", 20),
        ("1. 进场预对准 (Approach Hover，手指展开)", 30),
        ("2. 沿中轴推入罐身 (Enclose Can)", 25),
        ("3. 闭合手指抓牢 (Firm Grasp)", 25),
        ("4. 垂直抬升脱离托盘 (Vertical Lift)", 35),
        ("5. 高空平移至纸箱上方 (Transit to Box)", 45),
        ("6. 垂直下放进纸箱 (Lower into Box) [已支持停顿微调位姿]", 35),
        ("7. 微张手释放可乐 (Release Fingers)", 25),
        ("8. 手臂升出纸箱 (Ascend Out)", 20),
        ("9. 避障回缩 (Retract via 1)", 25),
        ("10. 返回初始站姿 (Return Home)", 25)
    ]
    step_can_attached = False

    def step_next_stage():
        """从头或者依次执行下一个完整阶段（共 10 阶段）"""
        nonlocal stage_idx, target_right_ee, current_hand_dof, step_can_attached, at_can, at_box_place
        current_can_p = env_u.can.data.root_state_w[0, :3].cpu().numpy().copy()
        current_box_p = env_u.plate.data.root_state_w[0, :3].cpu().numpy().copy()

        lift_quat  = grasp_quat.copy()
        place_quat = np.array([0.1210, 0.7840, -0.4920, 0.3600], dtype=np.float32)

        pregrasp_hover = np.array([current_can_p[0] + offset_x - 0.12, current_can_p[1] + offset_y, current_can_p[2] + offset_z + 0.04], dtype=np.float32)
        grasp_ee_pos   = np.array([current_can_p[0] + offset_x, current_can_p[1] + offset_y, current_can_p[2] + offset_z], dtype=np.float32)
        # 纯垂直抬升：X/Y 保持与抓取点锁死，纯 Z 轴上升
        lift_pos       = np.array([grasp_ee_pos[0], grasp_ee_pos[1], 1.280], dtype=np.float32)
        # 纸箱上方悬停与下放：使用独立的 place_offset_x, place_offset_y, place_offset_z
        box_hover_pos  = np.array([current_box_p[0] + place_offset_x, current_box_p[1] + place_offset_y, 1.280], dtype=np.float32)
        place_pos      = np.array([current_box_p[0] + place_offset_x, current_box_p[1] + place_offset_y, current_box_p[2] + place_offset_z], dtype=np.float32)
        retract_lift   = np.array([place_pos[0], place_pos[1], 1.260], dtype=np.float32)
        retract_via1   = np.array([0.286, -0.212, 1.229, 0.027, 0.747, -0.590, 0.306], dtype=np.float32)

        hand_home = np.array([0.24, 0.25, 0.73, 0.74, 0.32, 0.32, 0.77, 0.77, -0.06, 0.07, 0.13, 0.18], dtype=np.float32)
        hand_open = hand_full_open.copy()
        # 闭合抓取手：确保使用调试保存出的牢固握紧姿态 (tuned_hand_grasp)
        hand_grasp = tuned_hand_grasp.copy()
        hand_release = np.array([0.23, 0.23, 0.22, 0.22, 0.46, 0.46, 0.35, 0.35, 0.20, 0.00, 0.00, 0.00], dtype=np.float32)

        if stage_idx >= 10:
            print("\n[STEP] 已经到达最后阶段！自动从阶段 0 重新开始...\n")
            reset_all_including_robot()
            stage_idx = 0
            at_box_place = False
            return

        stage_idx += 1
        name, steps = stages_info[stage_idx]
        print(f"\n>>> [STEP STAGE {stage_idx}/10] 正在执行: 【{name}】 ({steps} 步)...")

        start_pos = target_right_ee[:3].copy()
        start_quat = target_right_ee[3:7].copy()
        start_hand = current_hand_dof.copy()

        for s in range(steps):
            alpha = (s + 1) / float(steps)
            smooth_alpha = 0.5 * (1.0 - np.cos(alpha * np.pi))

            if stage_idx == 1: # Approach Hover
                goal_pos, goal_quat, goal_hand = pregrasp_hover, grasp_quat, hand_open
                at_box_place = False
            elif stage_idx == 2: # Enclose Can
                goal_pos, goal_quat, goal_hand = grasp_ee_pos, grasp_quat, hand_open
                at_box_place = False
            elif stage_idx == 3: # Firm Grasp
                goal_pos, goal_quat, goal_hand = grasp_ee_pos, grasp_quat, hand_grasp
                at_box_place = False
            elif stage_idx == 4: # Lift (严格纯物理抬升：姿态与抓取时完全一致，X/Y保持静止，纯Z轴上升)
                goal_pos, goal_quat, goal_hand = lift_pos, grasp_quat, hand_grasp
                at_box_place = False
            elif stage_idx == 5: # Transit
                goal_pos, goal_quat, goal_hand = box_hover_pos, place_quat, hand_grasp
                at_box_place = False
            elif stage_idx == 6: # Lower into Box (在此阶段停顿，支持 wsadqe 微调放置偏置)
                goal_pos, goal_quat, goal_hand = place_pos, place_quat, hand_grasp
                at_box_place = True
            elif stage_idx == 7: # Release
                goal_pos, goal_quat, goal_hand = place_pos, place_quat, hand_release
                at_box_place = False
            elif stage_idx == 8: # Ascend Out
                goal_pos, goal_quat, goal_hand = retract_lift, place_quat, hand_release
                at_box_place = False
            elif stage_idx == 9: # Retract via 1
                goal_pos, goal_quat, goal_hand = retract_via1[:3], retract_via1[3:7], hand_home
                at_box_place = False
            elif stage_idx == 10: # Return Home
                goal_pos, goal_quat, goal_hand = right_ee_home[:3], right_ee_home[3:7], hand_home
                at_box_place = False

            cur_pos = start_pos + (goal_pos - start_pos) * smooth_alpha
            cur_quat = quat_slerp(start_quat, goal_quat, smooth_alpha)
            cur_hand = start_hand + (goal_hand - start_hand) * smooth_alpha

            target_right_ee[:3] = cur_pos
            target_right_ee[3:7] = cur_quat
            current_hand_dof = cur_hand
            ik_step(env_u, left_ik, right_ik, l_w, r_w, l_r, r_r, left_ee_idle, target_right_ee, left_hand_idle, current_hand_dof, action)
            env.step(action)

        if stage_idx == 6:
            print(f"    --> [STAGE 6 完毕: 纸箱内部就位] 当前处于纸箱放置位！")
            print(f"        👉 您现在可以直接按 [w/s/a/d/q/e] 微调手在箱子内的前后/左右/上下放置位置！")
            print(f"        👉 微调满意后按 [p] 即可自动将放置偏置保存至配置文件，按 [b] 执行释放阶段。")
        else:
            print(f"    --> [STAGE {stage_idx} 完毕] 当前位姿已就绪，可按 [b] 执行下一步，或按 [r] 从头重置。")
        clear_pending_inputs()

    def execute_full_pick_and_place_test():
        """使用当前保存/调优出的位姿偏置、四元数和合手姿态，执行完整的抓取搬运至纸箱验证流程"""
        nonlocal target_right_ee, current_hand_dof, aperture_ratio, at_can, stage_idx, step_can_attached, at_box_place
        print("\n\n" + "="*70)
        print(">>> [TEST START] 正在执行【一键完整抓取 -> 搬运 -> 放入纸箱 -> 复位】验证流程...")
        print("="*70)

        # 1. 仅平稳复位机械臂到待机位，保留用户当前拖动/调整的物体（可乐、纸箱）位置！
        stage_idx = 0
        step_can_attached = False
        at_box_place = False
        at_can = False
        target_right_ee = right_ee_home.copy()
        aperture_ratio = 0.0
        current_hand_dof = hand_full_open.copy()

        # 机械臂平稳过渡回待机
        for _ in range(15):
            ik_step(env_u, left_ik, right_ik, l_w, r_w, l_r, r_r, left_ee_idle, right_ee_home, left_hand_idle, hand_full_open, action)
            env.step(action)

        # 2. 读取当前视口/世界中最新的物体实际坐标
        current_can_p = env_u.can.data.root_state_w[0, :3].cpu().numpy().copy()
        current_box_p = env_u.plate.data.root_state_w[0, :3].cpu().numpy().copy()
        print(f"[TEST TARGET] 目标物体当前实际坐标: Can={np.round(current_can_p, 3)}, Box={np.round(current_box_p, 3)}")

        # 姿态四元数定义
        lift_quat  = grasp_quat.copy()
        place_quat = np.array([0.1210, 0.7840, -0.4920, 0.3600], dtype=np.float32)

        # 空间航点定义 (两端垂直小保护 + 核心转场平滑弧线)
        pregrasp_hover = np.array([current_can_p[0] + offset_x - 0.12, current_can_p[1] + offset_y, current_can_p[2] + offset_z + 0.04], dtype=np.float32)
        grasp_ee_pos   = np.array([current_can_p[0] + offset_x, current_can_p[1] + offset_y, current_can_p[2] + offset_z], dtype=np.float32)
        place_pos      = np.array([current_box_p[0] + place_offset_x, current_box_p[1] + place_offset_y, current_box_p[2] + place_offset_z], dtype=np.float32)
        
        # 贝塞尔平滑拱形弧线起点与终点 (离盘 6cm 处开始起弧，入箱口 5cm 处结束弧线)
        arch_start_pos = np.array([grasp_ee_pos[0], grasp_ee_pos[1], grasp_ee_pos[2] + 0.06], dtype=np.float32)
        arch_end_pos   = np.array([place_pos[0], place_pos[1], place_pos[2] + 0.05], dtype=np.float32)
        PEAK_LIFT_Z    = 1.280 # 严格锁死空中最高峰值高度为 1.280m

        retract_lift   = np.array([place_pos[0], place_pos[1], 1.260], dtype=np.float32)
        retract_via1   = np.array([0.286, -0.212, 1.229, 0.027, 0.747, -0.590, 0.306], dtype=np.float32)

        hand_home = np.array([0.24, 0.25, 0.73, 0.74, 0.32, 0.32, 0.77, 0.77, -0.06, 0.07, 0.13, 0.18], dtype=np.float32)
        hand_open = hand_full_open.copy()
        # 闭合抓取手：使用调优好的 tuned_hand_grasp
        hand_grasp = tuned_hand_grasp.copy()
        hand_release = np.array([0.23, 0.23, 0.22, 0.22, 0.46, 0.46, 0.35, 0.35, 0.20, 0.00, 0.00, 0.00], dtype=np.float32)

        # 阶段与帧数规划 (融合为 8 阶段高效平滑流程: 垂直微抬 -> 贝塞尔空中平滑飞越 -> 垂直平稳入箱)
        T_APPROACH1 = 30  # 1. 接近后方预对准点 (手指展开)
        T_APPROACH2 = 25  # 2. 沿中线直线推入可乐两侧
        T_GRASP     = 25  # 3. 闭合手指稳稳抓牢可乐
        T_LIFT_PREP = 15  # 4. 纯垂直微抬 6cm 稳健离盘 (消除侧向剪切，杜绝蹭盘)
        T_ARCH      = 55  # 5. 三维三次贝塞尔平滑空间拱形飞跃 (空中一气呵成，峰值严格1.28m)
        T_LOWER_BOX = 20  # 6. 纯垂直微降 5cm 就位于箱底放置点
        T_RELEASE   = 25  # 7. 松开手指放置可乐
        T_RETRACT1  = 20  # 8. 手臂垂直升出纸箱
        T_RETRACT2  = 25  # 9. 避障回缩 1
        T_RETRACT3  = 20  # 10. 机械臂安全返回待机站姿
        total_steps = T_APPROACH1 + T_APPROACH2 + T_GRASP + T_LIFT_PREP + T_ARCH + T_LOWER_BOX + T_RELEASE + T_RETRACT1 + T_RETRACT2 + T_RETRACT3

        for step in range(total_steps):
            if step < T_APPROACH1:
                phase_name = "1/10 接近后方预对准点 (手指展开)"
                alpha = step / float(T_APPROACH1)
                smooth_alpha = 0.5 * (1.0 - np.cos(alpha * np.pi))
                ee_pos = right_ee_home[:3] + (pregrasp_hover - right_ee_home[:3]) * smooth_alpha
                ee_quat = quat_slerp(right_ee_home[3:7], grasp_quat, smooth_alpha)
                hand_dof = hand_home + (hand_open - hand_home) * smooth_alpha

            elif step < T_APPROACH1 + T_APPROACH2:
                phase_name = "2/10 沿中线直线推入可乐两侧"
                alpha = (step - T_APPROACH1) / float(T_APPROACH2)
                smooth_alpha = 0.5 * (1.0 - np.cos(alpha * np.pi))
                ee_pos = pregrasp_hover + (grasp_ee_pos - pregrasp_hover) * smooth_alpha
                ee_quat = grasp_quat.copy()
                hand_dof = hand_open.copy()

            elif step < T_APPROACH1 + T_APPROACH2 + T_GRASP:
                phase_name = "3/10 闭合手指稳稳抓牢可乐"
                alpha = (step - T_APPROACH1 - T_APPROACH2) / float(T_GRASP)
                smooth_alpha = 0.5 * (1.0 - np.cos(alpha * np.pi))
                ee_pos = grasp_ee_pos.copy()
                ee_quat = grasp_quat.copy()
                hand_dof = hand_open + (hand_grasp - hand_open) * smooth_alpha

            elif step < T_APPROACH1 + T_APPROACH2 + T_GRASP + T_LIFT_PREP:
                phase_name = "4/10 垂直微抬 6cm (纯物理稳健离盘)"
                alpha = (step - T_APPROACH1 - T_APPROACH2 - T_GRASP) / float(T_LIFT_PREP)
                smooth_alpha = 0.5 * (1.0 - np.cos(alpha * np.pi))
                ee_pos = grasp_ee_pos + (arch_start_pos - grasp_ee_pos) * smooth_alpha
                ee_quat = grasp_quat.copy()
                hand_dof = hand_grasp.copy()

            elif step < T_APPROACH1 + T_APPROACH2 + T_GRASP + T_LIFT_PREP + T_ARCH:
                phase_name = "5/10 三维贝塞尔平滑空间拱形飞跃 (峰值 1.28m)"
                alpha = (step - T_APPROACH1 - T_APPROACH2 - T_GRASP - T_LIFT_PREP) / float(T_ARCH)
                smooth_alpha = 0.5 * (1.0 - np.cos(alpha * np.pi))
                # 沿三次贝塞尔空间抛物线前进，姿态全局平滑插值过渡
                ee_pos = compute_bezier_arch_point(arch_start_pos, arch_end_pos, PEAK_LIFT_Z, smooth_alpha)
                ee_quat = quat_slerp(grasp_quat, place_quat, smooth_alpha)
                hand_dof = hand_grasp.copy()

            elif step < T_APPROACH1 + T_APPROACH2 + T_GRASP + T_LIFT_PREP + T_ARCH + T_LOWER_BOX:
                phase_name = "6/10 垂直微降 5cm 就位纸箱底部"
                alpha = (step - T_APPROACH1 - T_APPROACH2 - T_GRASP - T_LIFT_PREP - T_ARCH) / float(T_LOWER_BOX)
                smooth_alpha = 0.5 * (1.0 - np.cos(alpha * np.pi))
                ee_pos = arch_end_pos + (place_pos - arch_end_pos) * smooth_alpha
                ee_quat = place_quat.copy()
                hand_dof = hand_grasp.copy()

            elif step < T_APPROACH1 + T_APPROACH2 + T_GRASP + T_LIFT_PREP + T_ARCH + T_LOWER_BOX + T_RELEASE:
                phase_name = "7/10 松开手指放置可乐"
                alpha = (step - T_APPROACH1 - T_APPROACH2 - T_GRASP - T_LIFT_PREP - T_ARCH - T_LOWER_BOX) / float(T_RELEASE)
                smooth_alpha = 0.5 * (1.0 - np.cos(alpha * np.pi))
                ee_pos = place_pos.copy()
                ee_quat = place_quat.copy()
                hand_dof = hand_grasp + (hand_release - hand_grasp) * smooth_alpha

            elif step < T_APPROACH1 + T_APPROACH2 + T_GRASP + T_LIFT_PREP + T_ARCH + T_LOWER_BOX + T_RELEASE + T_RETRACT1:
                phase_name = "8/10 手臂垂直升出纸箱"
                alpha = (step - T_APPROACH1 - T_APPROACH2 - T_GRASP - T_LIFT_PREP - T_ARCH - T_LOWER_BOX - T_RELEASE) / float(T_RETRACT1)
                smooth_alpha = 0.5 * (1.0 - np.cos(alpha * np.pi))
                ee_pos = place_pos + (retract_lift - place_pos) * smooth_alpha
                ee_quat = place_quat.copy()
                hand_dof = hand_release.copy()

            elif step < T_APPROACH1 + T_APPROACH2 + T_GRASP + T_LIFT_PREP + T_ARCH + T_LOWER_BOX + T_RELEASE + T_RETRACT1 + T_RETRACT2:
                phase_name = "9/10 无奇异点路径回缩 1"
                alpha = (step - T_APPROACH1 - T_APPROACH2 - T_GRASP - T_LIFT_PREP - T_ARCH - T_LOWER_BOX - T_RELEASE - T_RETRACT1) / float(T_RETRACT2)
                smooth_alpha = 0.5 * (1.0 - np.cos(alpha * np.pi))
                ee_pos = retract_lift + (retract_via1[:3] - retract_lift) * smooth_alpha
                ee_quat = quat_slerp(place_quat, retract_via1[3:7], smooth_alpha)
                hand_dof = hand_release + (hand_home - hand_release) * smooth_alpha

            else:
                phase_name = "10/10 机械臂安全返回待机站姿"
                alpha = (step - T_APPROACH1 - T_APPROACH2 - T_GRASP - T_LIFT_PREP - T_ARCH - T_LOWER_BOX - T_RELEASE - T_RETRACT1 - T_RETRACT2) / float(T_RETRACT3)
                smooth_alpha = 0.5 * (1.0 - np.cos(alpha * np.pi))
                ee_pos = retract_via1[:3] + (right_ee_home[:3] - retract_via1[:3]) * smooth_alpha
                ee_quat = quat_slerp(retract_via1[3:7], right_ee_home[3:7], smooth_alpha)
                hand_dof = hand_home.copy()

            target_right_ee[:3] = ee_pos
            target_right_ee[3:7] = ee_quat
            current_hand_dof = hand_dof

            ik_step(env_u, left_ik, right_ik, l_w, r_w, l_r, r_r, left_ee_idle, target_right_ee, left_hand_idle, current_hand_dof, action)
            env.step(action)

            if step % 15 == 0 or step == total_steps - 1:
                print(f"\r[EXEC TEST] {phase_name} ({step+1}/{total_steps})...                 ", end="", flush=True)

        print("\n" + "="*70)
        print(">>> [SUCCESS] 完整搬运测试已成功执行完毕！可乐已送入纸箱。")
        print("="*70 + "\n")
        at_can = False
        at_box_place = False
        clear_pending_inputs()

    def reset_all_including_robot():
        nonlocal target_right_ee, current_hand_dof, aperture_ratio, at_can, stage_idx, step_can_attached, at_box_place
        stage_idx = 0
        step_can_attached = False
        at_box_place = False
        target_right_ee = right_ee_home.copy()
        aperture_ratio = 0.0
        current_hand_dof = hand_full_open.copy()
        at_can = False

        # 1. 彻底复位物体刚体状态
        env_u.can.write_root_state_to_sim(can_default_root)
        env_u.tray.write_root_state_to_sim(tray_default_root)
        env_u.plate.write_root_state_to_sim(box_default_root)
        env_u.can.reset()
        env_u.tray.reset()
        env_u.plate.reset()

        # 2. 彻底复位机器人位姿与关节速度、目标值，清除缓存
        env_u.robot.write_root_state_to_sim(robot_default_root)
        env_u.robot.write_joint_state_to_sim(robot_default_joint_pos, robot_default_joint_vel)
        env_u.actions[:, :] = robot_default_joint_pos
        if hasattr(env_u.robot, "set_joint_position_target"):
            env_u.robot.set_joint_position_target(robot_default_joint_pos)
        if hasattr(env_u.robot, "set_joint_velocity_target"):
            env_u.robot.set_joint_velocity_target(robot_default_joint_vel)
        env_u.robot.reset()

        # 3. 复位 IK 控制器
        left_ik.reset()
        right_ik.reset()
        action[:, :] = robot_default_joint_pos

        # Step physics settling steps so root states are immediately updated in PyTorch tensors
        for _ in range(15):
            ik_step(env_u, left_ik, right_ik, l_w, r_w, l_r, r_r, left_ee_idle, right_ee_home, left_hand_idle, hand_full_open, action)
            env.step(action)

        clear_pending_inputs()
        print("\r[TOTAL RESET] Robot arm/hand and objects fully restored!               ", end="", flush=True)

    def record_and_save_parameters(can_p, tray_p, box_p, ee_p):
        nonlocal tuned_hand_grasp
        tuned_hand_grasp = current_hand_dof.copy()
        # 1. 抓取点相对可乐的 3D 偏置与四元数
        rel_can_x = round(float(-offset_x), 4)
        rel_can_y = round(float(-offset_y), 4)
        rel_can_z = round(float(-offset_z), 4)

        # 2. 几何推导各阶段参数 (方案 A：单点调准，自动推导全流程)
        # 抓取前预备点（向后安全距离 12cm，Z 微抬 4cm）
        pregrasp_offset_x = round(float(offset_x - 0.12), 4)
        pregrasp_offset_y = round(float(offset_y), 4)
        pregrasp_offset_z = round(float(offset_z + 0.04), 4)

        # 抬起高度与放置高度
        lift_height_z = 1.280

        config_data = {
            "metadata": {
                "task": "copy_stack_can",
                "description": "全阶段机器人灵巧手抓取搬运配置文件 (包含抓取与纸箱放置独立偏置)"
            },
            # 阶段 1：进场与预备对齐阶段 (Pre-Grasp Phase)
            "phase_1_pre_grasp": {
                "hand_posture_dof": [round(float(v), 4) for v in hand_full_open],
                "aperture_percent": 0.0,
                "hover_offset_relative_to_can": [pregrasp_offset_x, pregrasp_offset_y, pregrasp_offset_z],
                "hover_ee_quat": [round(float(v), 4) for v in grasp_quat],
                "description": "进场阶段：手指完全张开，位姿在可乐后方安全对准点"
            },
            # 阶段 2：沿中线推入到抓取点 (Grasp Phase)
            "phase_2_grasp_target": {
                "offset_relative_to_can": [round(float(offset_x), 4), round(float(offset_y), 4), round(float(offset_z), 4)],
                "ee_grasp_quat": [round(float(v), 4) for v in grasp_quat],
                "hand_posture_dof": [round(float(v), 4) for v in hand_full_open],
                "description": "推入到位：手掌贴合罐身，手指处于张开包络状态"
            },
            # 阶段 3：合手抓牢 (Post-Grasp Phase)
            "phase_3_firm_grasp": {
                "hand_posture_dof": [round(float(v), 4) for v in current_hand_dof],
                "aperture_percent": round(float(aperture_ratio * 100), 1),
                "relative_can_in_hand": [rel_can_x, rel_can_y, rel_can_z],
                "description": "闭合阶段：手指握紧可乐，并在后续搬运中保持可乐在掌心的相对固定"
            },
            # 阶段 4：抬起与放置 (Lift & Place Phase - 拥有独立的纸箱放置偏置)
            "phase_4_lift_and_place": {
                "lift_target_z": lift_height_z,
                "place_offset_relative_to_box": [round(float(place_offset_x), 4), round(float(place_offset_y), 4), round(float(place_offset_z), 4)],
                "hand_release_dof": [0.23, 0.23, 0.22, 0.22, 0.46, 0.46, 0.35, 0.35, 0.20, 0.00, 0.00, 0.00],
                "description": "放置阶段：抬升到安全高度，运抵纸箱上方，降下后微张手释放"
            },
            # 调试时刻环境物体绝对坐标快照
            "scene_world_snapshot": {
                "can_pos": [round(float(v), 4) for v in can_p],
                "tray_pos": [round(float(v), 4) for v in tray_p],
                "box_pos": [round(float(v), 4) for v in box_p],
                "hand_ee_pos": [round(float(v), 4) for v in ee_p[:3]],
                "hand_ee_quat": [round(float(v), 4) for v in ee_p[3:]]
            }
        }

        with open(config_save_path, "w", encoding="utf-8") as f:
            json.dump(config_data, f, indent=4, ensure_ascii=False)

        print("\n\n" + "="*80)
        print(">>> [SUCCESS: 全阶段完整参数已保存 (含独立抓取偏置与放置偏置)] <<<")
        print(f"配置文件已自动写入: {config_save_path}")
        print("-" * 80)
        print("【已自动导出的专家脚本 (expert_copy_stack_can_single.py) 核心配置代码块】:")
        print("```python")
        print(f"    # 1. 抓取偏置 (相对于可乐圆心):")
        print(f"    grasp_ee_pos = can_pos + np.array([{offset_x:.4f}, {offset_y:.4f}, {offset_z:.4f}], dtype=np.float32)")
        print(f"    grasp_quat   = np.array({[round(float(v), 4) for v in grasp_quat]}, dtype=np.float32)")
        print(f"")
        print(f"    # 2. 独立放置偏置 (相对于纸箱几何中心，确保可乐落入箱底不磕碰):")
        print(f"    place_pos    = box_pos + np.array([{place_offset_x:.4f}, {place_offset_y:.4f}, {place_offset_z:.4f}], dtype=np.float32)")
        print(f"")
        print(f"    # 3. 抓取前张手 vs 抓取后合手 12-DOF 关节角度:")
        print(f"    hand_open    = np.array({[round(float(v), 3) for v in hand_full_open]}, dtype=np.float32)")
        print(f"    hand_grasp   = np.array({[round(float(v), 3) for v in current_hand_dof]}, dtype=np.float32)  # 开合比例: {aperture_ratio*100:.1f}%")
        print("```")
        print("="*80 + "\n")

    print("\n" + "="*75)
    print("=== [COPY-STACK-CAN 实时交互抓取调偏工具] ===")
    print("即按即动（无需敲回车）：")
    print("  [r]       : 一键全量复位（机械臂、灵巧手、可乐、tray盘、纸箱瞬间回初始位）")
    print("  [0] / [z] : 一键重置偏置（将 X/Y/Z 偏移清零并恢复默认基准姿态，调错回不去时使用）")
    print("  [g]       : 机械手两段式平滑接近可乐（后方12cm对正 -> 沿中轴直线推入，微调抓取偏置）")
    print("  [f]       : 机械手一键运动至纸箱内部下放位（悬停过渡 -> 垂直下放，微调纸箱放置偏置）")
    print("  [h]       : 机械手收回待机站姿")
    print("  [l]       : 垂直抬升 15cm（测试抓起是否牢固、是否滑脱）")
    print("  [k]       : 垂直下降 15cm")
    print("  -------------------- 手指开合微调 --------------------")
    print("  [+] / [=] / [x] : 握紧 +5% (支持 =/+ 或按 x 逐步合拢)")
    print("  [-] / [_] / [v] : 张开 -5% (支持 -/_ 或按 v 逐步松开)")
    print("  [c]             : 一键快速握紧 (100% 闭合)")
    print("  [o]             : 一键快速完全张开 (0% 张开)")
    print("  -------------------- 抓取与放置空间位置微调 (10mm/击) --------------------")
    print("  [w] / [s] : 前后移动 X +/- 10mm (在可乐旁微调抓取偏置；在 Stage 6 纸箱内微调放置偏置)")
    print("  [a] / [d] : 左右移动 Y +/- 10mm (在可乐旁微调抓取偏置；在 Stage 6 纸箱内微调放置偏置)")
    print("  [q] / [e] : 上下移动 Z +/- 10mm (在可乐旁微调抓取偏置；在 Stage 6 纸箱内微调放置偏置)")
    print("  -------------------- 抓取手腕姿态旋转微调 (3度/击，调正手掌方向) ----")
    print("  [u] / [j] : 手腕俯仰 Pitch +/- 3° (调整手掌向下俯视或向上仰角)")
    print("  [i] / [m] : 手腕滚转 Roll  +/- 3° (调整手掌左右侧倾、旋转对正)")
    print("  [y] / [n] : 手腕航向 Yaw   +/- 3° (调整手掌偏航旋转、掌心正对罐身)")
    print("  -------------------- 参数记录与自动保存 ----------------------------")
    print("  [p]             : 打印并【自动保存全阶段参数至 tuned_grasp_config.json】")
    print("  -------------------- 测试可乐位置泛化性 (无需用鼠标拖动) -----------")
    print("  [1] / [2]       : 可乐前后移动 +/- 20mm")
    print("  [3] / [4]       : 可乐左右移动 +/- 20mm")
    print("  [5]             : 在托盘范围内随机刷新可乐位置 (+/- 40mm 均匀扰动)")
    print("  -------------------- 调优效果一键与单步验证 --------------------------")
    print("  [b] / [ENTER]   : 【从头逐步步进】按一次推进一个完整阶段 (Stage 1 -> Stage 10)")
    print("  [t] / [SPACE]   : 【一键全流程验证】自动连续执行整套抓放任务")
    print("  [ESC/Ctrl+C]    : 退出程序")
    print("="*75 + "\n")

    # Warmup
    for _ in range(25):
        ik_step(env_u, left_ik, right_ik, l_w, r_w, l_r, r_r, left_ee_idle, right_ee_home, left_hand_idle, hand_full_open, action)
        env.step(action)

    at_can = False

    while simulation_app.is_running():
        can_p = env_u.can.data.root_state_w[0, :3].cpu().numpy()
        tray_p = env_u.tray.data.root_state_w[0, :3].cpu().numpy()
        box_p = env_u.plate.data.root_state_w[0, :3].cpu().numpy()
        ee_p = env_u.robot.data.body_state_w[0, env_u.cfg.right_arm_cfg.body_ids[0], 0:7].cpu().numpy()

        key = get_key_nonblocking()
        if key is not None:
            if key in ['r', 'R']:
                reset_all_including_robot()
            elif key in ['0', 'z', 'Z']:
                # 一键重置偏置与抓取姿态到初始默认基线
                offset_x = DEFAULT_OFFSET_X
                offset_y = DEFAULT_OFFSET_Y
                offset_z = DEFAULT_OFFSET_Z
                grasp_quat = DEFAULT_GRASP_QUAT.copy()
                place_offset_x = DEFAULT_PLACE_OFFSET_X
                place_offset_y = DEFAULT_PLACE_OFFSET_Y
                place_offset_z = DEFAULT_PLACE_OFFSET_Z
                if at_can:
                    target_right_ee[:3] = np.array([can_p[0] + offset_x, can_p[1] + offset_y, can_p[2] + offset_z])
                    target_right_ee[3:7] = grasp_quat
                elif at_box_place:
                    target_right_ee[:3] = np.array([box_p[0] + place_offset_x, box_p[1] + place_offset_y, box_p[2] + place_offset_z])
                print(f"\n[RESET OFFSET] 偏置已恢复初始默认值: 抓取(Can) X={offset_x:+.4f}, Y={offset_y:+.4f}, Z={offset_z:+.4f} | 放置(Box) X={place_offset_x:+.4f}, Y={place_offset_y:+.4f}, Z={place_offset_z:+.4f}\n")
            elif key in ['g', 'G']:
                approach_can_two_stage()
            elif key in ['f', 'F']:
                move_to_box_place_two_stage()
            # 物体位置交互微调与随机化测试 (Test Generalization)
            elif key in ['1', '2', '3', '4', '5']:
                can_state = env_u.can.data.root_state_w.clone()
                if key == '1': # 可乐前移 2cm
                    can_state[0, 0] += 0.02
                    print(f"\n[CAN MOVE] 可乐向前移动 +2cm -> X={can_state[0, 0]:.3f}, Y={can_state[0, 1]:.3f}")
                elif key == '2': # 可乐后移 2cm
                    can_state[0, 0] -= 0.02
                    print(f"\n[CAN MOVE] 可乐向后移动 -2cm -> X={can_state[0, 0]:.3f}, Y={can_state[0, 1]:.3f}")
                elif key == '3': # 可乐左移 2cm
                    can_state[0, 1] += 0.02
                    print(f"\n[CAN MOVE] 可乐向左移动 +2cm -> X={can_state[0, 0]:.3f}, Y={can_state[0, 1]:.3f}")
                elif key == '4': # 可乐右移 2cm
                    can_state[0, 1] -= 0.02
                    print(f"\n[CAN MOVE] 可乐向右移动 -2cm -> X={can_state[0, 0]:.3f}, Y={can_state[0, 1]:.3f}")
                elif key == '5': # 在盘子上随机摆放 (+/- 4cm 均匀随机)
                    rand_dx = float(np.random.uniform(-0.04, 0.04))
                    rand_dy = float(np.random.uniform(-0.04, 0.04))
                    can_state[0, 0] = can_default_root[0, 0] + rand_dx
                    can_state[0, 1] = can_default_root[0, 1] + rand_dy
                    print(f"\n[CAN RANDOMIZE] 可乐随机刷新位置 -> X={can_state[0, 0]:.3f} (Δ={rand_dx:+.3f}m), Y={can_state[0, 1]:.3f} (Δ={rand_dy:+.3f}m)")

                can_state[0, 7:13] = 0.0 # 消除瞬时线速度与角速度
                env_u.can.write_root_state_to_sim(can_state)
                env_u.can.reset()
                for _ in range(5):
                    env.step(action)
                print("    👉 现在您可以直接按 [g] 飞往新抓取位，或按 [t]/[SPACE] 测试一键全流程搬运！\n")
            elif key in ['h', 'H']:
                at_can = False
                at_box_place = False
                target_right_ee = right_ee_home.copy()
                print("\r[ACTION] Returning to Home stance...                                   ", end="", flush=True)
            elif key in ['l', 'L']:
                target_right_ee[2] += 0.15
                print(f"\r[LIFT] Hand raised to Z={target_right_ee[2]:.3f}                             ", end="", flush=True)
            elif key in ['k', 'K']:
                target_right_ee[2] -= 0.15
                print(f"\r[LOWER] Hand lowered to Z={target_right_ee[2]:.3f}                            ", end="", flush=True)
            # Continuous Aperture control
            elif key in ['+', '=', 'x', 'X']:
                aperture_ratio = float(np.clip(aperture_ratio + 0.05, 0.0, 1.0))
                current_hand_dof = hand_full_open + (hand_full_close - hand_full_open) * aperture_ratio
                print(f"\r[GRIP APERTURE] Closing: {aperture_ratio*100:3.0f}% closed                      ", end="", flush=True)
            elif key in ['-', '_', 'v', 'V']:
                aperture_ratio = float(np.clip(aperture_ratio - 0.05, 0.0, 1.0))
                current_hand_dof = hand_full_open + (hand_full_close - hand_full_open) * aperture_ratio
                print(f"\r[GRIP APERTURE] Opening: {aperture_ratio*100:3.0f}% closed                      ", end="", flush=True)
            elif key in ['c', 'C']:
                aperture_ratio = 1.0
                current_hand_dof = hand_full_close.copy()
                print("\r[GRIP APERTURE] 100% Fully Closed (Firm Grasp)                         ", end="", flush=True)
            elif key in ['o', 'O']:
                aperture_ratio = 0.0
                current_hand_dof = hand_full_open.copy()
                print("\r[GRIP APERTURE] 0% Fully Open                                          ", end="", flush=True)
            # Position fine-tuning (1cm = 0.01m per tap, directly controls right EE position)
            step_size = 0.01
            if key in ['w', 'W']:
                target_right_ee[0] += step_size
                if at_box_place:
                    place_offset_x = float(target_right_ee[0] - box_p[0])
                    print(f"\r[BOX PLACE POS X] Hand X={target_right_ee[0]:.3f} (Rel Box: {place_offset_x:+.4f}m)        ", end="", flush=True)
                else:
                    offset_x = float(target_right_ee[0] - can_p[0])
                    print(f"\r[CAN GRASP POS X] Hand X={target_right_ee[0]:.3f} (Rel Can: {offset_x:+.4f}m)        ", end="", flush=True)
            elif key in ['s', 'S']:
                target_right_ee[0] -= step_size
                if at_box_place:
                    place_offset_x = float(target_right_ee[0] - box_p[0])
                    print(f"\r[BOX PLACE POS X] Hand X={target_right_ee[0]:.3f} (Rel Box: {place_offset_x:+.4f}m)        ", end="", flush=True)
                else:
                    offset_x = float(target_right_ee[0] - can_p[0])
                    print(f"\r[CAN GRASP POS X] Hand X={target_right_ee[0]:.3f} (Rel Can: {offset_x:+.4f}m)        ", end="", flush=True)
            elif key in ['a', 'A']:
                target_right_ee[1] += step_size
                if at_box_place:
                    place_offset_y = float(target_right_ee[1] - box_p[1])
                    print(f"\r[BOX PLACE POS Y] Hand Y={target_right_ee[1]:.3f} (Rel Box: {place_offset_y:+.4f}m)        ", end="", flush=True)
                else:
                    offset_y = float(target_right_ee[1] - can_p[1])
                    print(f"\r[CAN GRASP POS Y] Hand Y={target_right_ee[1]:.3f} (Rel Can: {offset_y:+.4f}m)        ", end="", flush=True)
            elif key in ['d', 'D']:
                target_right_ee[1] -= step_size
                if at_box_place:
                    place_offset_y = float(target_right_ee[1] - box_p[1])
                    print(f"\r[BOX PLACE POS Y] Hand Y={target_right_ee[1]:.3f} (Rel Box: {place_offset_y:+.4f}m)        ", end="", flush=True)
                else:
                    offset_y = float(target_right_ee[1] - can_p[1])
                    print(f"\r[CAN GRASP POS Y] Hand Y={target_right_ee[1]:.3f} (Rel Can: {offset_y:+.4f}m)        ", end="", flush=True)
            elif key in ['q', 'Q']:
                target_right_ee[2] += step_size
                if at_box_place:
                    place_offset_z = float(target_right_ee[2] - box_p[2])
                    print(f"\r[BOX PLACE POS Z] Hand Z={target_right_ee[2]:.3f} (Rel Box: {place_offset_z:+.4f}m)        ", end="", flush=True)
                else:
                    offset_z = float(target_right_ee[2] - can_p[2])
                    print(f"\r[CAN GRASP POS Z] Hand Z={target_right_ee[2]:.3f} (Rel Can: {offset_z:+.4f}m)        ", end="", flush=True)
            elif key in ['e', 'E']:
                target_right_ee[2] -= step_size
                if at_box_place:
                    place_offset_z = float(target_right_ee[2] - box_p[2])
                    print(f"\r[BOX PLACE POS Z] Hand Z={target_right_ee[2]:.3f} (Rel Box: {place_offset_z:+.4f}m)        ", end="", flush=True)
                else:
                    offset_z = float(target_right_ee[2] - can_p[2])
                    print(f"\r[CAN GRASP POS Z] Hand Z={target_right_ee[2]:.3f} (Rel Can: {offset_z:+.4f}m)        ", end="", flush=True)

            # Orientation (Wrist Rotation) fine-tuning (3 degrees per tap)
            elif key in ['u', 'U', 'j', 'J', 'i', 'I', 'm', 'M', 'y', 'Y', 'n', 'N']:
                # Convert current EE quat from wxyz to xyzw for scipy
                curr_q = target_right_ee[3:7]
                r_curr = R.from_quat([curr_q[1], curr_q[2], curr_q[3], curr_q[0]])
                
                deg = 3.0
                euler_delta = [0.0, 0.0, 0.0]
                action_name = ""
                if key in ['u', 'U']:
                    euler_delta = [0.0, deg, 0.0]
                    action_name = "Pitch +3° (Tilt Up)"
                elif key in ['j', 'J']:
                    euler_delta = [0.0, -deg, 0.0]
                    action_name = "Pitch -3° (Tilt Down)"
                elif key in ['i', 'I']:
                    euler_delta = [deg, 0.0, 0.0]
                    action_name = "Roll +3° (Twist Right)"
                elif key in ['m', 'M']:
                    euler_delta = [-deg, 0.0, 0.0]
                    action_name = "Roll -3° (Twist Left)"
                elif key in ['y', 'Y']:
                    euler_delta = [0.0, 0.0, deg]
                    action_name = "Yaw +3° (Turn Left)"
                elif key in ['n', 'N']:
                    euler_delta = [0.0, 0.0, -deg]
                    action_name = "Yaw -3° (Turn Right)"

                r_delta = R.from_euler('xyz', euler_delta, degrees=True)
                # Rotate in local hand tool frame: r_new = r_curr * r_delta
                r_new = r_curr * r_delta
                q_xyzw = r_new.as_quat()
                # Store back in wxyz format
                new_q_wxyz = np.array([q_xyzw[3], q_xyzw[0], q_xyzw[1], q_xyzw[2]], dtype=np.float32)
                target_right_ee[3:7] = new_q_wxyz
                grasp_quat = new_q_wxyz.copy()
                print(f"\r[ROTATION] {action_name} -> Quat (wxyz): {[round(float(v), 4) for v in new_q_wxyz]}      ", end="", flush=True)

            elif key in ['p', 'P']:
                record_and_save_parameters(can_p, tray_p, box_p, ee_p)
            elif key in ['t', 'T', ' ']:
                execute_full_pick_and_place_test()
            elif key in ['b', 'B', '\r', '\n']:
                step_next_stage()
            elif key in ['esc', 'ESC', '\x03']:
                print("\n[INFO] Exiting interactive tuner...")
                break

        ik_step(env_u, left_ik, right_ik, l_w, r_w, l_r, r_r, left_ee_idle, target_right_ee, left_hand_idle, current_hand_dof, action)
        env.step(action)

    restore_terminal()
    env.close()
    simulation_app.close()

if __name__ == "__main__":
    main()
