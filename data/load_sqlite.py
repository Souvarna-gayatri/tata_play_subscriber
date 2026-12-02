from contextlib import closing
from pathlib import Path
import sqlite3

import pandas as pd


data_dir = Path(__file__).resolve().parent

with closing(sqlite3.connect(data_dir / "tataplay.db")) as connection:
    for table in ("subscribers", "recharges", "plans"):
        frame = pd.read_csv(data_dir / "clean" / f"{table}.csv")
        frame.to_sql(table, connection, if_exists="replace", index=False)
        print(f"Loaded {len(frame)} rows into {table}.")
