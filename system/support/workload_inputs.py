"""Tiny reproducible histories for cross-checking the two SQL frontends."""

import json
from datetime import datetime, timedelta
from fractions import Fraction as F

from support.workload import COHORTS

EPOCH = datetime(1970, 1, 1)


def micros(date):
    return (datetime.fromisoformat(date) - EPOCH) // timedelta(microseconds=1)


def sample_tpc():
    start = micros("2000-01-01")
    end = micros("2010-01-01")
    change = micros("2004-01-02")
    jan = micros("2005-01-01")
    day = 86_400_000_000
    return {
        "orders_state": [
            (1, 1, "O", 1500, start, jan + day),
            (1, 1, "F", 1500, jan + day, end),
            (2, 1, "O", 4200, jan, jan + 4 * day),
            (2, 1, "F", 4200, jan + 4 * day, end),
            (3, 2, "O", 1000, jan + day, jan + 6 * day),
            (3, 2, "F", 1000, jan + 6 * day, end),
            (4, 3, "O", 2000, jan + 3 * day, end),
            (5, 1, "O", 1100, jan - day, jan + 2 * day),
        ],
        "customer_balance_state": [
            (1, 8500, start, jan + 2 * day),
            (1, 17000, jan + 2 * day, end),
            (2, 100, start, end),
            (3, 500000, start, end),
        ],
        "partsupp_availqty_state": [
            (1, 1, 10, start, jan + 2 * day),
            (1, 1, 11, jan + 2 * day, end),
            (2, 2, 9, start, jan),
            (2, 2, 8, jan, jan + 3 * day),
            (2, 2, 7, jan + 3 * day, end),
            (3, 1, 8, start, end),
        ],
        "customer_nation_app_state": [
            (1, 13, start, change),
            (1, 24, change, 253402214400000000),
            (2, 13, start, change),
            (2, 24, change, end),
            (3, 24, change, 253402214400000000),
        ],
        "partsupp_supplycost_app_state": [
            (1, 1, 4000, start, change),
            (1, 1, 4300, change, jan),
            # Equal prices on adjacent versions still have different endpoints.
            (1, 1, 4300, jan, jan + day),
            (1, 1, 5000, jan + day, end),
            (1, 2, 100, start, change),
            (1, 2, 101, change, end),
        ],
    }


COLUMNS = {
    "orders_state": ["orderkey", "custkey", "status", "totalprice_cents", "sys_start", "sys_end"],
    "customer_balance_state": ["custkey", "acctbal_cents", "sys_start", "sys_end"],
    "partsupp_availqty_state": ["partkey", "suppkey", "availqty", "sys_start", "sys_end"],
    "customer_nation_app_state": ["custkey", "nationkey", "app_start", "app_end"],
    "partsupp_supplycost_app_state": ["partkey", "suppkey", "supplycost_cents", "app_start", "app_end"],
}


def tpc_inputs(connection, directory=None):
    data = sample_tpc()
    if directory is not None:
        for name, columns in COLUMNS.items():
            path = directory / (name + ".parquet")
            source = connection.read_parquet(str(path))
            if source.shape[0] > 100000:
                raise ValueError("Use a small generated sample for the exact local reference.")
            data[name] = source.project(",".join(columns)).fetchall()
    for name, columns in COLUMNS.items():
        types = ",".join(k + (" VARCHAR" if k == "status" else " BIGINT") for k in columns)
        if directory is None:
            connection.execute(f"CREATE TABLE {name}({types})")
            marks = ",".join("?" for _ in columns)
            connection.executemany(f"INSERT INTO {name} VALUES ({marks})", data[name])
        else:
            connection.read_parquet(str(directory / (name + ".parquet"))).create_view(name)
    tpc_views(connection)

    def row(a, b, **fields):
        return dict(valid_from=F(a, 10**6), valid_to=F(b, 10**6), **fields)

    return {
        "orders": [
            row(a, b, order_id=str(i), custkey=str(c), status=status, price=F(v, 100))
            for i, c, status, v, a, b in data["orders_state"]
        ],
        "cust": [
            row(a, b, customer_id=str(k), bal=F(v, 100)) for k, v, a, b in data["customer_balance_state"]
        ],
        "inventory": [
            row(a, b, part_supplier=f"{k}|{s}", stock=v)
            for k, s, v, a, b in data["partsupp_availqty_state"]
        ],
        "residence": [
            row(a, b, customer_id=str(k), value=0, nationkey=v, original_app_end=b)
            for k, v, a, b in data["customer_nation_app_state"]
        ],
        "supply": [
            row(
                a,
                b,
                part_supplier=f"{k}|{s}",
                value=v,
                supplycost=v,
                original_app_start=a,
                original_app_end=b,
            )
            for k, s, v, a, b in data["partsupp_supplycost_app_state"]
        ],
    }


def spot_inputs(connection, provider):
    """Include price changes at a month boundary, a gap and a count crossing 100."""
    aws = provider == "aws"
    table = f"vivace_d2_expansion_{'aws' if aws else 'azure'}_icp_20261024"
    attr = "SPS" if aws else "Savings"
    cohort = COHORTS[provider]
    fields = list(json.loads(cohort[0]))
    columns = ",".join(k + " VARCHAR" for k in fields)
    connection.execute(f"""CREATE TABLE {table}({columns}, "From" TIMESTAMP, "To" TIMESTAMP,
        SpotPrice DOUBLE, SPS BIGINT, "IF" BIGINT, Savings BIGINT, Ceased BOOLEAN, atom_id VARCHAR)""")
    items = []

    def emit(key, start, end, cents, favorable):
        begin = datetime(2025, 4, 1) + timedelta(days=start)
        finish = datetime(2025, 4, 1) + timedelta(days=end)
        rec = json.loads(key)
        score = 3 if favorable else 1
        discount = 50 if favorable else 15
        items.append(
            (
                tuple(rec[k] for k in fields)
                + (begin, finish, cents / 100, score, 10, discount, False, begin.strftime("%Y-%m")),
                dict(
                    instance_id=key,
                    Region=rec["Region"],
                    valid_from=begin.isoformat() + "+00:00",
                    valid_to=finish.isoformat() + "+00:00",
                    SpotPrice=F(cents, 100),
                    **{attr: score if aws else discount},
                ),
            )
        )

    # Two adjacent files preserve a price across the boundary for key 1.
    for key, lo, hi, cents, ok in [
        (0, -6, 0, 4, True),
        (0, 0, 3, 6, False),
        (0, 4, 7, 4, True),
        (1, -6, 0, 3, False),
        (1, 0, 4, 3, True),
        (1, 4, 7, 5, True),
        (2, -5, 0, 5, True),
        (2, 0, 2, 2, False),
        (2, 2, 7, 1, True),
        (3, -4, 0, 6, False),
        (3, 0, 7, 7, True),
    ]:
        emit(cohort[key], lo, hi, cents, ok)
    for i in range(102):
        synthetic = dict(json.loads(cohort[0]), InstanceType="synthetic-%03d" % i, Region="example")
        emit(
            json.dumps(synthetic, separators=(",", ":")),
            0 if i < 101 else 1,
            2 if i < 2 else 3,
            3,
            i % 2 == 0,
        )
    values = [r[0] for r in items]
    connection.executemany(f"INSERT INTO {table} VALUES (" + ",".join("?" for _ in values[0]) + ")", values)
    return {"spot": [r[1] for r in items]}


def tpc_views(connection, scales=(1, 2, 4, 8, 16), core_only=False):
    for h in scales:
        for name in COLUMNS:
            if core_only and "_app_" in name:
                continue
            connection.execute(f"CREATE VIEW vivace_tpcbih_h{h}_m{h * 10}_{name}_mp16 AS FROM {name}")
    for h in (4, 8):
        if h not in scales:
            continue
        for table, select in (
            (
                "orders_state",
                """orderkey AS "key", to_json(struct_pack("key" := custkey)) AS custkey,
               status, totalprice_cents::DECIMAL(18,2) / 100 AS "value" """,
            ),
            (
                "partsupp_availqty_state",
                """partkey::VARCHAR || '|' || suppkey::VARCHAR AS "key",
               availqty AS "value" """,
            ),
        ):
            connection.execute(f"""
              CREATE VIEW vivace_yt_20261025_h{h}_m{h * 10}_{table}_us_mp16 AS
              WITH years AS (SELECT y AS tile_year, epoch_us(make_date(y,1,1)) AS lo,
                    epoch_us(make_date(y+1,1,1)) AS hi FROM range(2000,2010) AS r(y))
              SELECT {select}, tile_year, greatest(sys_start, lo) AS "from", least(sys_end,hi) AS "to"
              FROM {table}, years WHERE sys_start < hi AND sys_end > lo""")
