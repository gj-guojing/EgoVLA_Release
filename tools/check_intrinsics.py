import pyarrow.parquet as pq
import numpy as np

parquet_path = "/mnt/data/guojing/Downloads/egodex_parquet/EgoDex_Image_999_0000.parquet"
table = pq.read_table(parquet_path)
df = table.to_pandas()
cam_intrinsics = np.array(df.iloc[100]['cam_intrinsics']).reshape(3, 3)
print("Intrinsics:")
print(cam_intrinsics)
