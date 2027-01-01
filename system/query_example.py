"""Run the paper's interval SQL on a small CSV of orders, using exact arithmetic."""

import argparse
import csv
from decimal import Decimal
from pathlib import Path

from support.offline import BASE, install

install()
from vivace import History, SQLSession


def evaluate(file, statement, start, end):
    with file.open(encoding="utf-8", newline="") as stream:
        rows = [dict(row, price=Decimal(row["price"])) for row in csv.DictReader(stream)]
    table = History(key="order_id", value="price", attributes={"status": "string", "custkey": "string"})
    db = SQLSession({"orders": table}, rows={"orders": rows})
    return db.sql(statement.read_text(encoding="utf-8"), {"window_start": start, "window_end": end})


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--orders", type=Path, default=BASE / "orders.csv")
    cli.add_argument("--sql", type=Path, default=BASE.parent / "queries/vivace/R3b.sql")
    cli.add_argument("--start", default="2001-02-01")
    cli.add_argument("--end", default="2001-04-01")
    args = cli.parse_args()
    for row in evaluate(args.orders, args.sql, args.start, args.end):
        print("   ".join(f"{name} = {value}" for name, value in row.items()))
