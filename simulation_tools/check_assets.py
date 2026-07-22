import sys
from omni.isaac.lab.app import AppLauncher
app_launcher = AppLauncher(headless=True)
simulation_app = app_launcher.app

import omni.isaac.lab.sim as sim_utils
import omni.isaac.lab.utils.math as math_util
import numpy as np

# Load the old table and new table, and check their bounding boxes
# We can use USD APIs or just spawn them and check
