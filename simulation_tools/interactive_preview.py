import argparse
from omni.isaac.lab.app import AppLauncher

parser = argparse.ArgumentParser()
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()

# Start with GUI (no headless)
app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

import gymnasium as gym
import omni.isaac.lab_tasks  # noqa: F401
from omni.isaac.lab_tasks.utils import parse_env_cfg

def main():
    env_cfg = parse_env_cfg("Humanoid-Custom-Insert-Cans-v0", num_envs=1)
    env_cfg.randomize = False
    env_cfg.spawn_background = True
    env_cfg.room_idx = 1
    env_cfg.table_idx = 1
    
    env = gym.make("Humanoid-Custom-Insert-Cans-v0", cfg=env_cfg)
    env.reset()
    
    print("[INFO] Environment loaded! You can now freely inspect the scene in the Isaac Sim viewport.")
    print("[INFO] Close the Isaac Sim window to exit.")
    
    # Keep the application running so the user can interact with the GUI
    while simulation_app.is_running():
        simulation_app.update()

    simulation_app.close()

if __name__ == "__main__":
    main()
