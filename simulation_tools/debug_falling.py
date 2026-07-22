import argparse
import os

from omni.isaac.lab.app import AppLauncher
app_launcher = AppLauncher(headless=True, enable_cameras=True)
simulation_app = app_launcher.app

import cv2
import gymnasium as gym
import omni.isaac.lab_tasks  # noqa: F401
import humanoid.tasks  # noqa: F401
from omni.isaac.lab_tasks.utils import parse_env_cfg

def main():
    env_cfg = parse_env_cfg("Humanoid-Custom-Insert-Cans-v0", num_envs=1)
    env_cfg.randomize = False
    env_cfg.spawn_background = True
    env_cfg.room_idx = 1
    env_cfg.table_idx = 1
    
    env = gym.make("Humanoid-Custom-Insert-Cans-v0", cfg=env_cfg)
    obs, _ = env.reset()
    
    for step in [0, 10]:
        rgb = env.unwrapped.scene.sensors["main_camera"].data.output["rgb"]
        if hasattr(rgb, "cpu"):
            rgb = rgb.cpu().numpy()
        img = rgb[0]
        img_bgr = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
        cv2.imwrite(f"/home/guojing/.gemini/antigravity-cli/brain/d5e70229-49b3-40c5-b86c-5372bc5d14b6/env_preview_step{step}.jpg", img_bgr)
        print(f"[SUCCESS] Image saved for step {step}")
        for _ in range(10):
            env.step(env.unwrapped.action_space.sample() * 0)

    simulation_app.close()

if __name__ == "__main__":
    main()
