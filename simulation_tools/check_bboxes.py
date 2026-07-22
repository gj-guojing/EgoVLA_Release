import argparse
from omni.isaac.lab.app import AppLauncher
app_launcher = AppLauncher(headless=True)
simulation_app = app_launcher.app

from pxr import Usd, UsdGeom, Gf

def get_usd_bbox(usd_path):
    stage = Usd.Stage.Open(usd_path)
    if not stage:
        return None
    bbox_cache = UsdGeom.BBoxCache(Usd.TimeCode.Default(), ['default', 'proxy', 'render'])
    bound = bbox_cache.ComputeWorldBound(stage.GetPseudoRoot())
    range_bbox = bound.ComputeAlignedRange()
    min_pt = range_bbox.GetMin()
    max_pt = range_bbox.GetMax()
    size = [max_pt[i] - min_pt[i] for i in range(3)]
    center = [(max_pt[i] + min_pt[i])/2 for i in range(3)]
    return {"min": min_pt, "max": max_pt, "size": size, "center": center}

paths = [
    "/home/guojing/GitRepo/Ego_Humanoid_Manipulation_Benchmark/source/extensions/humanoid.tasks/humanoid/tasks/custom_insert_cans/assets/demo0710/desk005/model_table_7.usd",
    "/home/guojing/GitRepo/Ego_Humanoid_Manipulation_Benchmark/source/extensions/humanoid.tasks/humanoid/tasks/custom_insert_cans/assets/demo0710/tray-color.usd",
    "/home/guojing/GitRepo/Ego_Humanoid_Manipulation_Benchmark/source/extensions/humanoid.tasks/humanoid/tasks/custom_insert_cans/assets/demo0710/storagebox/model_storage_box_0.usd",
    "/home/guojing/GitRepo/Ego_Humanoid_Manipulation_Benchmark/source/extensions/humanoid.tasks/humanoid/tasks/custom_insert_cans/assets/demo0710/drink064/model_drink064.usd",
    "/home/guojing/GitRepo/Ego_Humanoid_Manipulation_Benchmark/source/extensions/humanoid.tasks/humanoid/tasks/data/table/001.usd"
]

for p in paths:
    bbox = get_usd_bbox(p)
    if bbox:
        size = bbox['size']
        min_pt = bbox['min']
        max_pt = bbox['max']
        print(f"File: {p.split('/')[-1]}")
        print(f"  Size: {size[0]:.3f}, {size[1]:.3f}, {size[2]:.3f}")
        print(f"  Min/Max X: {min_pt[0]:.3f} / {max_pt[0]:.3f}")
        print(f"  Min/Max Y: {min_pt[1]:.3f} / {max_pt[1]:.3f}")
        print(f"  Min/Max Z: {min_pt[2]:.3f} / {max_pt[2]:.3f}")
        print()
