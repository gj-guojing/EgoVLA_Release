import pyarrow.parquet as pq

table = pq.read_table("/tmp/test_parquet/episode_000000.parquet")
print("Columns in the Parquet file:")
for col in table.column_names:
    print(f" - {col}")
