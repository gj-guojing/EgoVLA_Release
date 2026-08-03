import argparse
import os
from egodex_to_egovla import process_egodex_episode
from human_plan.dataset_preprocessing.utils.hf_dataset import save_data_to_parquet

if __name__ == "__main__":
    hdf5_file = "/mnt/data/guojing/Downloads/egodex/test/assemble_disassemble_soft_legos/0.hdf5"
    mp4_file = "/mnt/data/guojing/Downloads/egodex/test/assemble_disassemble_soft_legos/0.mp4"
    save_dir = "/mnt/data/guojing/Downloads/egodex_parquet"
    
    print(f"Processing single file: {hdf5_file}")
    seq_data = process_egodex_episode(hdf5_file, mp4_file)
    print(f"Frames processed: {len(seq_data)}")
    
    save_idx = 0
    chunk_id = 999
    skip_keys = ["rgb_obs", "language_label", "frame_count", "seq_name", "raw_width", "raw_height"]
    save_data_to_parquet(seq_data, save_idx, save_dir, chunk_id, "EgoDex_Image", skip_keys)
    print("Saved to chunk 999")
