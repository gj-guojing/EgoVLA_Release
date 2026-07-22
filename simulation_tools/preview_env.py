import transformers
import argparse
from omni.isaac.lab.app import AppLauncher

app_launcher = AppLauncher(enable_cameras=True, device="cuda", headless=True)
simulation_app = app_launcher.app

import cv2
import torch
import gymnasium as gym
import omni.isaac.lab_tasks  # noqa: F401
from humanoid.tasks.base_env.base_env import BaseEnv, BaseEnvCfg
from omni.isaac.lab.envs import DirectRLEnvCfg
from omni.isaac.lab_tasks.utils import parse_env_cfg

def main():
    env_cfg = parse_env_cfg("Humanoid-Custom-Insert-Cans-v0", num_envs=1)
    env_cfg.randomize = False
    env_cfg.spawn_background = True
    env_cfg.room_idx = 1
    env_cfg.table_idx = 1
    
    env = gym.make("Humanoid-Custom-Insert-Cans-v0", cfg=env_cfg)
    env.reset()
    
    action = torch.zeros((1, env.unwrapped.num_actions), device=env.unwrapped.robot.device)
    for _ in range(5):
        obs, *_ = env.step(action)
    
    # Save the 3rd person fixed view
    rgb_obs = obs["fixed_rgb"][0].cpu().numpy()
    # It might be in RGB format, cv2 expects BGR
    bgr_obs = cv2.cvtColor(rgb_obs, cv2.COLOR_RGB2BGR)
    cv2.imwrite("preview_fixed.jpg", bgr_obs)
    
    # Try saving egocentric view too
    try:
        ego_rgb = obs["ego_rgb"][0].cpu().numpy()
        bgr_ego = cv2.cvtColor(ego_rgb, cv2.COLOR_RGB2BGR)
        cv2.imwrite("preview_ego.jpg", bgr_ego)
    except:
        pass

    print("Preview images saved!")
    simulation_app.close()

if __name__ == "__main__":
    main()
