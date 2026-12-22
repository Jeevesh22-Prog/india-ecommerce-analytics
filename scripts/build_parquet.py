"""Rebuild data/raw/amazon_sale_report.parquet from the original CSV.

1. Download "Amazon Sale Report.csv" from the Kaggle "E-Commerce Sales Dataset"
   (https://www.kaggle.com/datasets/thedevastator/unlock-profits-with-e-commerce-sales-data).
2. python scripts/build_parquet.py "path/to/Amazon Sale Report.csv"
"""

import sys
from pathlib import Path

import duckdb

src = Path(sys.argv[1]).as_posix()
out = Path(__file__).resolve().parent.parent / "data" / "raw" / "amazon_sale_report.parquet"
out.parent.mkdir(parents=True, exist_ok=True)
con = duckdb.connect()
con.execute(
    f"""COPY (SELECT * EXCLUDE ("index", "Unnamed: 22") FROM read_csv_auto('{src}'))
        TO '{out.as_posix()}' (FORMAT parquet, COMPRESSION zstd)"""
)
print(f"{con.execute(f'SELECT COUNT(*) FROM read_parquet(?)', [out.as_posix()]).fetchone()[0]:,} rows -> {out}")
