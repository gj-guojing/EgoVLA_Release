import argparse
import sys
import os

from omni.isaac.lab.app import AppLauncher
parser = argparse.ArgumentParser()
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args(["--enable_cameras"])
app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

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

    print("[INFO] Environment is ready. Press Ctrl+C or close the window to exit.")
    
    try:
        while simulation_app.is_running():
            # Step the environment with empty actions to keep simulation alive
            env.step(env.unwrapped.action_space.sample() * 0)
    except KeyboardInterrupt:
        print("[INFO] Exiting preview...")
    finally:
        env.close()
        simulation_app.close()

if __name__ == "__main__":
    main()
