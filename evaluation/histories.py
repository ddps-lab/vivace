"""Table 3, registration and the two motivating comparisons in Figure 2."""

from reproduction.common import digest, group, near, number, read, require, total, unique
from .scope import paper, SCALES


def inventory():
    files = unique([r for r in read("inventory") if r["scope"] in ("original", "spot")], "name")
    for r in files.values():
        digest(r["sha256"])
    require(len(files) == 70, "Main input inventory")
    return files


def inputs():
    data = []
    files = inventory()
    native = unique(paper("history-lengths"), "name")
    require(native.keys() == {k for k, v in files.items() if v["scope"] == "original"}, "Duration scope")
    for scale in SCALES:
        keys = [k for k in native if k.startswith(scale + "_")]
        require(len(keys) == 5 and all(native[k]["rows"] == files[k]["rows"] for k in keys), scale)
        micros = sum(int(native[k]["duration_us"]) for k in keys)
        n = sum(int(native[k]["intervals"]) for k in keys)
        data.append(
            dict(
                source=scale,
                files=len(keys),
                rows=sum(int(files[k]["rows"]) for k in keys),
                size_gib=sum(int(files[k]["bytes"]) for k in keys) / 2**30,
                intervals=n,
                mean=micros / n / (365.25 * 86400 * 1e6),
                unit="years",
            )
        )
    groups = group(read("monthly-coverage"), "data")
    for name, key, source in (("aws 2024-01", "aws", "AWS"), ("azure 2025-03", "azure", "Azure")):
        months = groups[name]
        keys = [f"{key}/{r['month']}_INTERVAL.parquet" for r in months]
        require(
            len(set(keys)) == len(keys)
            and all(files[path]["rows"] == r["rows"] for path, r in zip(keys, months, strict=True)),
            name,
        )
        n = sum(int(i["rows"]) for i in months)
        intervals = n - sum(int(i["equal_at_previous_cut"]) for i in months)
        data.append(
            dict(
                source=source,
                files=len(keys),
                rows=n,
                size_gib=sum(int(files[k]["bytes"]) for k in keys) / 2**30,
                intervals=intervals,
                mean=sum(int(i["duration_us"]) for i in months) / intervals / 3.6e9,
                unit="hours",
            )
        )
    return data


def registration():
    """Count each file once. Orders and balances can share one registration call."""
    files = list(inventory().values())
    records = [r for r in read("registration") if r["scope"] in ("original", "spot")]
    results = []
    for trial, rows in group(records, "trial").items():
        unique(rows, "job")
        require(
            total(rows, "files") == len(files)
            and total(rows, "rows") == total(files, "rows")
            and total(rows, "source_bytes") == total(files, "bytes"),
            (trial, "registration coverage"),
        )
        for r in rows:
            duration = number(r["billed_ms"]) / 1000
            near(
                duration * number(r["memory_mib"]) / 1024 * 0.0000133334, number(r["compute_usd"]), r["job"]
            )
            near(
                sum(number(r[v + "_usd"]) for v in ("compute", "tmp", "invoke", "s3")),
                number(r["total_usd"]),
                r["job"],
            )
        results.append(
            dict(
                trial=trial,
                calls=len(rows),
                files=int(total(rows, "files")),
                input_bytes=int(total(rows, "source_bytes")),
                cents=total(rows, "total_usd") * 100,
            )
        )
    require(len(results) == 3, "Three registration rounds")
    return results


def motivation(warm):
    # This is the one-GiB illustration's published tariff. The billed scan
    # calculation in §6 instead uses the bytes of each measured query.
    costs = []
    for v in read("example-cost"):
        rate = int(v["archive_queries_per_hour"])
        q = number(v["qaas_scan_query_usd"])
        h = number(v["billing_hours_per_month"])
        costs.append(
            dict(
                queries_per_hour=rate,
                serverless_usd=q * rate * h,
                file_scan_usd=number(v["always_on_file_scan_monthly_usd"]),
                local_usd=number(v["always_on_loaded_db_monthly_usd"]),
            )
        )
    times = [
        dict(scale=r["source"], case=r["case"], base_s=r["base_s"], time_s=r["time_s"])
        for r in warm
        if r["query"] == "R3b" and r["source"] != "h16"
    ]
    return costs, times
