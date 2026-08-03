import json

with open("/mnt/data/guojing/Downloads/boden_dataset/annotation/0.json", "r") as f:
    d = json.load(f)

objs = d.get("objects", [])
for i in range(min(5, len(objs))):
    print(f"--- Object {i} ---")
    print("Category:", objs[i].get("category"))
    print("Feature type:", objs[i].get("feature_type"))
    print("Feature value:", objs[i].get("feature_value"))
    
    if "key_frames" in objs[i]:
        kfs = objs[i]["key_frames"]
        print(f"Number of key_frames: {len(kfs)}")
        if kfs:
            print(f"First key_frame keys: {kfs[0].keys()}")
            
print("\nScanning all objects for text annotations...")
for o in objs:
    if o.get("feature_type") == "text" or "text" in str(o.get("category", "")).lower():
        print(o.get("feature_value"))
