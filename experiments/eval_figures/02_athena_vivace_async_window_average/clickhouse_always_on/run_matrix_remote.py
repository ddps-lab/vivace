"""Warm ClickHouse measurement matrix — stdlib only, runs co-located with the server.

Reads the pre-rendered SQL from gen_queries.py and times each (form, window,
query) cell warm: one discarded warm-up call then N measured repeats, executed
with FORMAT Null so the server computes the full result but returns no rows
(isolating warm query-execution latency from client row deserialization, the
same method clickhouse-benchmark uses). Latency is the client wall of the HTTP
round-trip; with the client co-located on the instance (localhost) this is the
warm always-on service latency. Writes a per-repeat CSV whose schema matches the
Athena/VIVACE measurement tables so render_figure.py can read it directly.

No repo or third-party dependencies: this is meant to run on the bare EC2
instance (or a local checkout, against the Docker sim). Cost is left at 0 here; the
always-on monthly infra cost is applied at figure-render time.

  python3 run_matrix_remote.py --queries-json clickhouse_queries.json \
      --out clickhouse_matrix.csv --host 127.0.0.1 --port 8123
"""
from __future__ import annotations

import argparse
import csv
import json
import statistics
import time
import urllib.parse
import urllib.request
from pathlib import Path

CSV_FIELDS = [
    "engine", "form", "query", "window", "start", "end", "rep", "status",
    "wall_ms", "cost_usd", "bytes_scanned_mb", "engine_ms", "result_rows", "read_rows",
    "error_type", "error_message",
]


def run_one(host: str, port: int, database: str, sql: str, timeout_s: float) -> dict:
    body = (sql.rstrip().rstrip(";") + "\nFORMAT Null").encode()
    params = urllib.parse.urlencode(
        {"database": database, "wait_end_of_query": "1", "use_query_cache": "0"}
    )
    url = f"http://{host}:{port}/?{params}"
    req = urllib.request.Request(url, data=body, method="POST")
    t0 = time.perf_counter()
    try:
        with urllib.request.urlopen(req, timeout=timeout_s) as resp:
            resp.read()
            summary_raw = resp.headers.get("X-ClickHouse-Summary")
        wall_ms = (time.perf_counter() - t0) * 1000.0
    except Exception as exc:  # noqa: BLE001 — record any failure as an errored cell
        detail = getattr(exc, "read", lambda: b"")()
        msg = detail.decode(errors="replace") if detail else str(exc)
        return {
            "status": "error", "wall_ms": (time.perf_counter() - t0) * 1000.0,
            "error_type": type(exc).__name__, "error_message": msg[:300],
        }
    summary = {}
    if summary_raw:
        try:
            summary = json.loads(summary_raw)
        except ValueError:
            summary = {}
    return {
        "status": "ok",
        "wall_ms": wall_ms,
        "bytes_scanned_mb": int(summary.get("read_bytes", 0) or 0) / 1024 / 1024,
        "engine_ms": float(summary.get("elapsed_ns", 0) or 0) / 1e6,
        "result_rows": int(summary.get("result_rows", 0) or 0),
        "read_rows": int(summary.get("read_rows", 0) or 0),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--queries-json", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8123)
    ap.add_argument("--repeats", type=int, default=None, help="measured repeats (default: from JSON)")
    ap.add_argument("--warmups", type=int, default=1, help="discarded warm-up calls per cell")
    ap.add_argument("--timeout-s", type=float, default=900.0)
    args = ap.parse_args()

    spec = json.loads(args.queries_json.read_text())
    database = spec["database"]
    repeats = args.repeats if args.repeats is not None else int(spec["repeats"])
    cells = spec["cells"]

    rows: list[dict] = []
    started = time.perf_counter()
    print(f"[matrix] {len(cells)} cells x ({args.warmups} warmup + {repeats} measured) on {args.host}:{args.port}")
    for idx, cell in enumerate(cells, 1):
        base = {k: cell[k] for k in ("form", "query", "window", "start", "end")}
        # warm-up (discarded)
        for _ in range(args.warmups):
            run_one(args.host, args.port, database, cell["sql"], args.timeout_s)
        measured = []
        for rep in range(1, repeats + 1):
            res = run_one(args.host, args.port, database, cell["sql"], args.timeout_s)
            row = {"engine": "clickhouse", "rep": rep, "cost_usd": 0.0,
                   "error_type": "", "error_message": "", **base, **res}
            rows.append(row)
            if res["status"] == "ok":
                measured.append(res["wall_ms"])
        med = statistics.median(measured) if measured else float("nan")
        print(f"  [{idx:>3}/{len(cells)}] {cell['form']:20} {cell['window']:>3} {cell['query']:9} "
              f"median={med:8.1f} ms  ({len(measured)}/{repeats} ok)")

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=CSV_FIELDS, restval="")
        w.writeheader()
        w.writerows(rows)
    ok = sum(1 for r in rows if r["status"] == "ok")
    err = len(rows) - ok
    print(f"[matrix] wrote {len(rows)} rows ({ok} ok, {err} err) to {args.out} in {time.perf_counter()-started:.1f}s")
    if err:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
