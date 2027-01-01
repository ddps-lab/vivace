"""RQ1. End-to-end latency, total cost and comparisons by configuration."""

from hashlib import sha256
from math import ceil, floor
from statistics import median

from reproduction.common import (
    ROOT,
    digest,
    end_to_end,
    group,
    med,
    near,
    number,
    require,
    total,
    unique,
)

from .scope import GOALS, SCALES, identity, paper, repeats


def athena_cost(scanned):
    """Study tariff. Round scan volume up to MiB and bill a minimum of ten."""
    mib = 2**20
    return 5 * max(10, (int(scanned) + mib - 1) // mib) / mib


def athena(cases):
    observations = paper("athena")
    values = {}
    for (k, form), runs in group(observations, "case", "form").items():
        repeats(runs, field="trial")
        path = ROOT / "queries/athena" / f"{k}-{form}.sql"
        fingerprint = sha256(path.read_bytes()).hexdigest()
        require(all(r["sql_sha256"] == fingerprint for r in runs), (k, form, "SQL identity"))
        require(len({r["table_rows"] for r in runs}) == 1, (k, form, "result count"))
        require(
            all(number(r["table_seconds"]) >= number(r["engine_ms"]) / 1000 for r in runs), (k, "clock")
        )
        values[k, form] = (
            med(runs, "table_seconds"),
            100 * median(athena_cost(r["scan_bytes"]) for r in runs),
        )
    result = {}
    for k, case in cases.items():
        timed = case["query"] in ("R3a", "R3b", "R6", "S6", "S7", "S8", "S9")
        require(((k, "time") in values) == timed, (k, "time-partitioned SQL"))
        base = values[k, "base"]
        split = values.get((k, "time"))
        # Use the cost of the faster SQL variant. Minimizing cost independently
        # here would describe a different comparison.
        form = "time" if split and split[0] < base[0] else "base"
        t, c = values[k, form]
        result[k] = dict(
            base_s=base[0],
            base_cents=base[1],
            time_s=split[0] if split else "",
            time_cents=split[1] if split else "",
            best_form=form,
            athena_s=t,
            athena_cents=c,
        )
    require(len(values) == 81, "Athena statements")
    return result


def servers(cases):
    functions = group(paper("duckdb-lambda"), "case")
    answers = unique(paper("answers"), "case")
    disks = group(paper("local-disks"), "case", "engine")
    require(len(functions) == 40 and len(disks) == 80, "TPC-BiH comparisons")
    results = {}
    for k, rows in functions.items():
        require(cases[k]["dataset"] == "TPC-BiH", (k, "baseline scope"))
        repeats(rows, field="trial")
        bills = []
        for r in rows:
            digest(r["answer_sha256"])
            require(answers[k]["answer_sha256"] == r["answer_sha256"], (k, "DuckDB answer"))
            require(r["delivery"] in ("inline", "s3"), (k, "delivery"))
            # arm64 at 10 GiB with 9.5 GiB of chargeable scratch space.
            charge = number(r["billed_ms"]) / 1000 * (10 * 0.0000133334 + 9.5 * 0.0000000309) + 2e-7
            near(charge, number(r["lambda_usd"]), (k, "Lambda bill"))
            inputs = (int(r["profile_gets"]) + int(r["profile_heads"])) * 4e-7
            outputs = (5e-6 + 4e-7) if r["delivery"] == "s3" else 0
            bills.append(charge + inputs + outputs)
        results[k] = dict(single_s=med(rows, "seconds"), single_cents=100 * median(bills))
        for engine in ("ebs", "mobility"):
            runs = disks[k, engine]
            repeats(runs, field="trial")
            results[k][engine + "_s"] = med(runs, "seconds")
    return results


def warm(cases, choices):
    clocks = group(paper("preparation"), "choice")
    ath = athena(cases)
    other = servers(cases)
    result = []
    for k, case in cases.items():
        row = dict(**identity(case), window=case["window"], workload=case["dataset"], **ath[k])
        for g, pct in GOALS.items():
            selected = choices[k, pct]
            runs = clocks[k + g]
            repeats(runs, 5)
            require(
                all(number(r["preparation_s"]) >= number(r["graph_s"]) > 0 for r in runs),
                (k, g, "preparation"),
            )
            prep = med(runs, "preparation_s")
            execution = selected["execution_s"]
            elapsed = end_to_end(prep, execution)
            row.update(
                {
                    g + "_" + field: v
                    for field, v in dict(
                        config=selected["config"],
                        stages=selected["stages"],
                        tiers=selected["tiers"],
                        preparation_s=prep,
                        execution_s=execution,
                        total_s=elapsed,
                        cents=100 * selected["usd"],
                        speedup=row["athena_s"] / elapsed,
                    ).items()
                }
            )
        if k in other:
            row.update(other[k])
        result.append(row)
    return result


def headlines(rows):
    out = []
    for workload, items in group(rows, "workload").items():
        for g in GOALS:
            cost = total(items, g + "_cents")
            bill = total(items, "athena_cents")
            out.append(
                dict(
                    workload=workload,
                    goal=g,
                    cases=len(items),
                    faster=sum(r[g + "_speedup"] > 1 for r in items),
                    speedup=med(items, g + "_speedup"),
                    total_s=total(items, g + "_total_s"),
                    athena_s=total(items, "athena_s"),
                    total_cents=cost,
                    athena_cents=bill,
                    savings_pct=100 * (1 - cost / bill),
                )
            )
    return out


def scaling(rows):
    out = []
    for h in SCALES:
        items = [r for r in rows if r["source"] == h]
        require(len(items) == 8, (h, "scale"))
        row = dict(scale=h)
        for field in ("base_s", "athena_s", "single_s", "ebs_s", "mobility_s", "L_total_s", "C_total_s"):
            row[field] = total(items, field)
        for g in GOALS:
            # Bar segments add up to the end-to-end result, including the
            # per-configuration millisecond rounding used by the published study.
            for col in (g + "_preparation_s", g + "_execution_s"):
                row[col] = sum(round(r[col], 3) for r in items)
            near(row[g + "_preparation_s"] + row[g + "_execution_s"], row[g + "_total_s"], h)
        out.append(row)
    return out


def coalescing(cases):
    source = unique(paper("athena-coalescing"), "case", "trial")
    client = unique(paper("client-coalescing"), "case", "trial")
    trials = unique(paper("athena"), "case", "form", "trial")
    expected = {
        (k, str(i))
        for k, x in cases.items()
        if x["query"] in ("S1", "S2", "S3", "S4")
        for i in range(1, 4)
    }
    require(expected == source.keys() == client.keys(), "S1–S4 coverage")
    out = []
    for (k, i), a in source.items():
        row = trials[k, "base", i]
        b = client[k, i]
        keys = ("instancetier " if cases[k]["source"] == "Azure" else "") + "instancetype region az"
        require(
            (a["exchange"], a["keys"], a["ordered_windows"]) == ("HASH", keys, "2"), (k, "window plan")
        )
        require(
            a["engine_ms"] == row["engine_ms"]
            and a["stage_output"] == row["table_rows"] == b["result_rows"],
            (k, "window output"),
        )
        require(b["united_without_sort"] == "True", (k, "client merge"))
        out.append(
            dict(
                **identity(cases[k]),
                trial=i,
                athena_input=a["stage_input"],
                leaf_rows=b["part_rows"],
                output_rows=b["result_rows"],
                client_merge_s=b["client_merge_s"],
            )
        )
    return out


def quantile(values, p):
    s = sorted(values)
    i = p * (len(s) - 1)
    return s[floor(i)] + (i - floor(i)) * (s[ceil(i)] - s[floor(i)])


def distribution_summary(warm):
    rows = []
    engines = {
        "Vivace L": ("L_total_s", "L_cents"),
        "Vivace C": ("C_total_s", "C_cents"),
        "Athena Base": ("base_s", "base_cents"),
        "Athena Best": ("athena_s", "athena_cents"),
        "DuckDB on Lambda": ("single_s", "single_cents"),
        "DuckDB on EC2": ("ebs_s", None),
        "MobilityDB": ("mobility_s", None),
    }
    for name, (a, b) in engines.items():
        for unit, key in (("seconds", a), ("cents", b)):
            if not key:
                continue
            vals = [r[key] for r in warm]
            rows.append(
                dict(
                    engine=name,
                    unit=unit,
                    minimum=min(vals),
                    q1=quantile(vals, 0.25),
                    median=median(vals),
                    q3=quantile(vals, 0.75),
                    maximum=max(vals),
                    total=sum(vals),
                )
            )
    return rows
