import json

with open("/mnt/data/guojing/Downloads/boden_dataset/annotation/0.json", "r") as f:
    d = json.load(f)

objs = d.get("objects", [])
print(f"Total objects: {len(objs)}")
if objs:
    print(objs[0].keys())
    print("Example object type:", objs[0].get("type"))
    if "frames" in objs[0]:
        print("Frames in object:", len(objs[0]["frames"]))
        print("First frame of object:", objs[0]["frames"][0])

