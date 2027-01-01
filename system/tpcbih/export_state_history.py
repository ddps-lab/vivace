#!/usr/bin/env python3
"""Export system-time state histories from a generated TPC-BiH run.

R2-R6 read their tables along system time only. Each output is a single-valued
history: one row per key and maximal system period with a constant value,
[sys_start, sys_end) in microseconds since 1970-01-01, open end = 9999-12-31.

* orders_state: orderkey, custkey, status, totalprice_cents. ORDERS keeps one
  application-time version per key, so its system versions are the history.
* customer_balance_state: custkey, acctbal_cents. CUSTOMER can hold several
  application-time versions per key at one system time; a balance update
  rewrites all of them, so every row that starts at a given system time
  carries the balance valid from then. The history takes one value per start
  time (checked) and merges equal neighbours.
* partsupp_availqty_state: partkey, suppkey, availqty, built the same way.

Usage: export_state_history.py RUN_DIR   (writes RUN_DIR/state/, refuses to overwrite)
"""
import json
import argparse
import pathlib
import sys
import time

import duckdb

INF_US = 253402214400000000  # 9999-12-31 00:00:00 UTC in microseconds


def export_application(run, *, threads=3, relation='customer_nation_app_state'):
    """Append current-system application histories; preserve system exports.

    R1 merges adjacent equal nation states. R7 preserves the prices and
    validity boundaries of every current source version. Its answer includes
    both validity spans of an adjacent pair, even across an equal-price run.
    """
    run = pathlib.Path(run)
    out = run / 'state'
    out.mkdir(exist_ok=True)
    name = relation
    definitions = {
        'customer_nation_app_state': ('customer', 'c_custkey AS custkey', 'custkey', 'nationkey',
            'c_nationkey', 'visible_time_begin', 'visible_time_end', 'visible_time'),
        'partsupp_supplycost_app_state': ('partsupp', 'ps_partkey AS partkey, ps_suppkey AS suppkey',
            'partkey, suppkey', 'supplycost_cents', 'CAST(round(ps_supplycost * 100) AS BIGINT)',
            'validity_time_begin', 'validity_time_end', 'validity_time'),
    }
    table, rename, keys_sql, value, expression, start, end, axis = definitions[name]
    keys = keys_sql.split(', ')
    join = ' AND '.join(f'a.{k}=b.{k}' for k in keys)
    path = out / (name + '.parquet')
    if path.exists():
        raise FileExistsError(path)
    con = duckdb.connect()
    con.execute(f'SET threads={int(threads)}')
    con.read_parquet(str(run / (table + '.parquet'))).create_view('supplied_app')
    con.execute(f"""CREATE TABLE current_app AS
        SELECT {rename}, {expression} AS {value},
               epoch_us({start}) AS app_start,
               epoch_us({end}) AS app_end
        FROM supplied_app
        WHERE epoch_us(sys_time_end) = {INF_US}""")
    source_rows, empty = con.execute('SELECT count(*), count(*) FILTER (WHERE app_start >= app_end) FROM current_app').fetchone()
    conflicts = con.execute(f'''SELECT count(*) FROM current_app a JOIN current_app b
        ON {join} AND a.app_start < b.app_end AND b.app_start < a.app_end
        WHERE a.app_start < a.app_end AND b.app_start < b.app_end
          AND a.{value} IS DISTINCT FROM b.{value}''').fetchone()[0]
    if conflicts:
        raise ValueError(f'{name}: {conflicts} conflicting overlapping pairs')
    if name == 'partsupp_supplycost_app_state':
        # Same current-system rows as r7.current_application_sql. Keep the
        # exact original boundaries that R7 reports, including for equal prices.
        if empty:
            raise ValueError("R7 requires strictly positive application periods")
        con.execute("""COPY (
            SELECT partkey, suppkey, supplycost_cents, app_start, app_end,
                   CAST(partkey AS VARCHAR) || '/' || CAST(suppkey AS VARCHAR) AS key,
                   'all' AS "group", supplycost_cents AS value,
                   make_timestamp(app_start) AT TIME ZONE 'UTC' AS "From",
                   make_timestamp(app_end) AT TIME ZONE 'UTC' AS "To"
            FROM current_app ORDER BY key, "From")
            TO ? (FORMAT parquet, COMPRESSION zstd, ROW_GROUP_SIZE 131072)""", [str(path)])
    else:
        con.execute(f"""COPY (
            WITH ordered AS (
                SELECT *, max(app_end) OVER (PARTITION BY {keys_sql}, {value} ORDER BY app_start, app_end
                                            ROWS BETWEEN UNBOUNDED PRECEDING AND 1 PRECEDING) AS prev_end
                FROM current_app WHERE app_start < app_end),
            runs AS (
                SELECT *, sum(CASE WHEN prev_end >= app_start THEN 0 ELSE 1 END)
                          OVER (PARTITION BY {keys_sql}, {value} ORDER BY app_start, app_end) AS run
                FROM ordered),
            original AS (
                SELECT {keys_sql}, {value}, min(app_start) AS app_start, max(app_end) AS app_end
                FROM runs GROUP BY {keys_sql}, {value}, run)
            SELECT custkey, nationkey, app_start, app_end,
                   CAST(custkey AS VARCHAR) AS key, 'all' AS "group", nationkey AS value,
                   make_timestamptz(app_start) AS "From", make_timestamptz(app_end) AS "To"
            FROM original ORDER BY key, app_start, app_end)
            TO ? (FORMAT parquet, COMPRESSION zstd, ROW_GROUP_SIZE 131072)""", [str(path)])
    con.read_parquet(str(path)).create_view("exported")
    rows, keys, lo, hi = con.execute(f'SELECT count(*), count(DISTINCT ({keys_sql})), min(app_start), max(app_end) FROM exported').fetchone()
    non_contiguous, overlaps = con.execute(f'''SELECT count(*) FILTER (WHERE ns IS NOT NULL AND ns <> app_end),
        count(*) FILTER (WHERE ns < app_end) FROM (
        SELECT app_end, lead(app_start) OVER (PARTITION BY {keys_sql} ORDER BY app_start) AS ns FROM exported)''').fetchone()
    if name == 'partsupp_supplycost_app_state' and (rows != source_rows or non_contiguous):
        raise ValueError("R7 requires adjacent periods in their original order")
    summary = {name: {'rows': rows, 'keys': keys, 'min_start_us': lo, 'max_end_us': hi,
        'bytes': path.stat().st_size, 'source_current_rows': source_rows,
        'source_empty_periods_dropped': empty, 'empty_periods': 0,
        'conflicting_overlap_pairs': conflicts, 'overlapping_successors': overlaps,
        'non_contiguous_successors': non_contiguous, 'single_valued': overlaps == 0,
        'system_filter': 'sys_time_end = 9999-12-31', 'time_axis': axis,
        'time_unit': 'microseconds_since_unix_epoch', 'open_end_us': INF_US}}
    manifest = out / 'application_state_manifest.json'
    if manifest.exists():
        summary = {**json.loads(manifest.read_text()), **summary}
    manifest.write_text(json.dumps(summary, indent=2) + '\n')
    con.close()
    return summary


def coalesce_sql(table, key, value_expr, value_name):
    """Single-valued history of value_expr per key along system time."""
    return f"""
    WITH starts AS (
        SELECT {key}, epoch_us(sys_time_start) AS s, min({value_expr}) AS v, max({value_expr}) AS v_max
        FROM {table} GROUP BY ALL),
    seq AS (
        SELECT {key}, s, v, v_max,
               lead(s) OVER (PARTITION BY {key} ORDER BY s) AS next_s,
               lag(v) OVER (PARTITION BY {key} ORDER BY s) AS prev_v
        FROM starts),
    ends AS (
        SELECT {key}, max(epoch_us(sys_time_end)) AS last_end FROM {table} GROUP BY ALL),
    marked AS (
        SELECT q.*, coalesce(q.next_s, e.last_end) AS e,
               CASE WHEN q.prev_v IS NOT DISTINCT FROM q.v THEN 0 ELSE 1 END AS new_run
        FROM seq q JOIN ends e USING ({key})),
    runs AS (
        SELECT *, sum(new_run) OVER (PARTITION BY {key} ORDER BY s) AS run FROM marked)
    SELECT {key}, any_value(v) AS {value_name}, min(s) AS sys_start, max(e) AS sys_end,
           max(CASE WHEN v <> v_max THEN 1 ELSE 0 END) AS inconsistent
    FROM runs GROUP BY {key}, run"""


def main(run, threads=8):
    run = pathlib.Path(run)
    out = run / "state"
    if out.exists():
        sys.exit(f"{out} exists")
    out.mkdir()
    con = duckdb.connect()
    con.execute(f"SET threads={int(threads)}; SET memory_limit='12GB'")
    for t in ("customer", "orders", "partsupp"):
        con.execute(f"CREATE VIEW {t} AS SELECT * FROM read_parquet('{run / (t + '.parquet')}')")
    t0 = time.time()
    summary = {}
    con.execute(f"""COPY (
        SELECT o_orderkey AS orderkey, o_custkey AS custkey, o_orderstatus AS status,
               CAST(round(o_totalprice * 100) AS BIGINT) AS totalprice_cents,
               epoch_us(sys_time_start) AS sys_start, epoch_us(sys_time_end) AS sys_end
        FROM orders ORDER BY orderkey, sys_start)
        TO '{out / 'orders_state.parquet'}' (FORMAT parquet, COMPRESSION zstd)""")
    con.execute(f"""CREATE TABLE cb AS {coalesce_sql('customer', 'c_custkey',
                    'CAST(round(c_acctbal * 100) AS BIGINT)', 'acctbal_cents')}""")
    con.execute(f"""CREATE TABLE pq AS {coalesce_sql('partsupp', 'ps_partkey, ps_suppkey',
                    'ps_availqty', 'availqty')}""")
    for name, tab, key in (("customer_balance_state", "cb", "c_custkey"),
                           ("partsupp_availqty_state", "pq", "ps_partkey, ps_suppkey")):
        bad = con.execute(f"SELECT count(*) FROM {tab} WHERE inconsistent = 1").fetchone()[0]
        if bad:
            sys.exit(f"{name}: {bad} runs where rows starting together disagree")
        rename = "c_custkey AS custkey" if key == "c_custkey" else "ps_partkey AS partkey, ps_suppkey AS suppkey"
        cols = "acctbal_cents" if key == "c_custkey" else "availqty"
        con.execute(f"""COPY (SELECT {rename}, {cols}, sys_start, sys_end FROM {tab} ORDER BY ALL)
                        TO '{out / (name + '.parquet')}' (FORMAT parquet, COMPRESSION zstd)""")
    for name in ("orders_state", "customer_balance_state", "partsupp_availqty_state"):
        p = out / f"{name}.parquet"
        rows, nkeys, empty, lo, hi = con.execute(f"""
            SELECT count(*), count(DISTINCT {'orderkey' if name == 'orders_state' else ('custkey' if name.startswith('customer') else '(partkey, suppkey)')}),
                   count(*) FILTER (WHERE sys_start >= sys_end), min(sys_start), max(sys_end)
            FROM read_parquet('{p}')""").fetchone()
        summary[name] = {"rows": rows, "keys": nkeys, "empty_periods": empty,
                         "min_start_us": lo, "max_end_us": hi, "bytes": p.stat().st_size}
    # contiguity of the single-valued histories (no overlaps, no gaps between runs)
    for name, key in (("customer_balance_state", "custkey"), ("partsupp_availqty_state", "partkey, suppkey")):
        gaps = con.execute(f"""
            SELECT count(*) FROM (SELECT sys_end, lead(sys_start) OVER (PARTITION BY {key} ORDER BY sys_start) ns
                                  FROM read_parquet('{out / (name + '.parquet')}'))
            WHERE ns IS NOT NULL AND ns <> sys_end""").fetchone()[0]
        summary[name]["non_contiguous_successors"] = gaps
    summary["seconds"] = time.time() - t0
    with open(out / "state_manifest.json", "w") as f:
        json.dump(summary, f, indent=2)
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('run')
    parser.add_argument('--application', action='store_true')
    parser.add_argument('--threads', type=int, default=3)
    parser.add_argument('--relation', choices=['customer_nation_app_state', 'partsupp_supplycost_app_state'],
                        default='customer_nation_app_state')
    args = parser.parse_args()
    if args.application:
        print(json.dumps(export_application(args.run, threads=args.threads, relation=args.relation), indent=2))
    else:
        main(args.run, threads=args.threads)
