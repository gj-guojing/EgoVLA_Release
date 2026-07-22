
import argparse
from omni.isaac.lab.app import AppLauncher

parser = argparse.ArgumentParser()
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args(["--headless", "--enable_cameras"])
app_launcher = AppLauncher(args_cli)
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
    
    # Try to grab the camera image
    try:
        keys = list(env.unwrapped.scene.sensors.keys())
        print(f"Available sensors: {keys}")
        rgb = env.unwrapped.scene.sensors["fixed_camera"].data.output["rgb"]
        if hasattr(rgb, "cpu"):
            rgb = rgb.cpu().numpy()
        img = rgb[0]
        img_bgr = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
        cv2.imwrite("/home/guojing/.gemini/antigravity-cli/brain/d5e70229-49b3-40c5-b86c-5372bc5d14b6/env_preview_new.jpg", img_bgr)
        print("[SUCCESS] Image saved to env_preview_new.jpg")
    except Exception as e:
        print(f"[ERROR] Failed to save image: {e}")

    simulation_app.close()

if __name__ == "__main__":
    main()
