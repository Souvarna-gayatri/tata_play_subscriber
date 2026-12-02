from contextlib import closing
from pathlib import Path
import sqlite3

import pandas as pd


project_dir = Path(__file__).resolve().parent.parent
sql_path = project_dir / "sql" / "queries.sql"
statements = []
statement = ""
for line in sql_path.read_text(encoding="utf-8").splitlines(keepends=True):
    statement += line
    if sqlite3.complete_statement(statement):
        statements.append(statement)
        statement = ""
if statement.strip():
    raise ValueError(f"Incomplete SQL statement in {sql_path}")
if not statements:
    raise ValueError(f"No SQL queries found in {sql_path}")

database_path = project_dir / "data" / "tataplay.db"
if not database_path.is_file():
    raise FileNotFoundError(f"Database not found: {database_path}. Run data\\load_sqlite.py first.")

with closing(sqlite3.connect(database_path)) as connection:
    for number, query in enumerate(statements, start=1):
        result = pd.read_sql_query(query, connection)
        print(f"Q{number}")
        if number != 3:
            print(result.to_string(index=False))

        if number == 1:
            clean_dir = project_dir / "data" / "clean"
            recharges = pd.read_csv(clean_dir / "recharges.csv")
            subscribers = pd.read_csv(clean_dir / "subscribers.csv")
            plans = pd.read_csv(clean_dir / "plans.csv")
            grouped = (
                recharges.loc[recharges["status"] == "success"]
                .merge(subscribers, on="subscriber_id")
                .merge(plans, on="plan_id")
                .groupby("plan_name")
                .agg(
                    revenue_inr=("amount_inr", "sum"),
                    average_recharge_inr=("amount_inr", "mean"),
                    subscriber_count=("subscriber_id", "nunique"),
                )
            )
            expected = grouped.loc[["Premium"]].reset_index()
            expected["average_recharge_inr"] = expected["average_recharge_inr"].round(2)
            actual = result.loc[result["plan_name"] == "Premium"].reset_index(drop=True)
            pd.testing.assert_frame_equal(actual, expected, check_dtype=False)
            print("Pandas groupby confirms the Premium row.")
        elif number == 2:
            print(f"Subscribers without a successful recharge: {len(result)}")
            print(f"With zero months of tenure: {(result['tenure_months'] == 0).sum()}")
        elif number == 3:
            top_ranks = result.loc[result["spend_rank"] == 1].groupby("city").size()
            top_rows = result.loc[result["row_number"] == 1].groupby("city").size()
            print("Top-ranked subscribers per city:")
            print(pd.DataFrame({"rank_1": top_ranks, "row_number_1": top_rows}).to_string())
            print("First four Kolkata rows:")
            print(result.loc[result["city"] == "Kolkata"].head(4).to_string(index=False))
