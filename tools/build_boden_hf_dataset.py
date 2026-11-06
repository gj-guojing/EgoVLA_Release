import os
import glob
import pyarrow as pa
import pyarrow.parquet as pq
import datasets

def main():
    parquet_dir = "/mnt/data/guojing/Downloads/boden_dataset/egovla_parquet"
    out_hf_dir = "/home/guojing/GitRepo/EgoVLA_Release/data/boden_dataset_egovla_hf_merged"
    
    files = sorted(glob.glob(os.path.join(parquet_dir, "episode_*.parquet")))
    print(f"Found {len(files)} Parquet files in {parquet_dir}")
    
    all_tables = []
    for f in files:
        print(f"Reading {f}...")
        table = pq.read_table(f)
        all_tables.append(table)
        
    merged_table = pa.concat_tables(all_tables)
    print(f"Merged Parquet Table: {merged_table.num_rows} rows, {merged_table.num_columns} columns")
    
    ds = datasets.Dataset(merged_table)
    print(f"Saving HuggingFace Dataset to {out_hf_dir}...")
    ds.save_to_disk(out_hf_dir)
    print("HF DATASET SAVED SUCCESSFULLY!")

if __name__ == "__main__":
    main()
