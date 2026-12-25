"""Run the SQL workbook and export each answer as a CSV file."""
import sqlite3
from contextlib import closing

import pandas as pd

from src.data import DATA, REPORTS, ROOT, load_data


def main():
    raw = pd.read_csv(DATA)
    print("Original shape:", raw.shape)
    print("Duplicate IDs:", raw.customerID.duplicated().sum())
    print("Blank totals:", raw.TotalCharges.fillna("").astype(str).str.strip().eq("").sum())
    frame = load_data()
    REPORTS.mkdir(exist_ok=True)
    sql = (ROOT / "sql" / "analysis.sql").read_text(encoding="utf-8")
    with closing(sqlite3.connect(REPORTS / "churn.sqlite")) as db:
        frame.to_sql("customers", db, index=False, if_exists="replace")
        for block in sql.split("-- name: ")[1:]:
            name, query = block.strip().split("\n", 1)
            result = pd.read_sql_query(query, db)
            result.to_csv(REPORTS / f"{name}.csv", index=False)
            print(f"\n{name.upper()}\n{result.to_string(index=False)}")


if __name__ == "__main__":
    main()
