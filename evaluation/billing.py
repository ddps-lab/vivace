"""Price the metered operations using the rates in the study, in US dollars."""

from reproduction.common import near, number, require, unique


def storage_counts(tasks, client, result_bytes, gets, puts, worker_heads=0):
    """Separate source reads from exchange traffic, including result-part reads."""

    def quantity(operation, field):
        return sum(int((t.get("s3_requests") or {}).get(operation, {}).get(field, 0)) for t in tasks)

    return {
        "gets": gets,
        "puts": puts,
        "express_gets": min(gets, quantity("get", "n") + client.get("s3.GetObject", 0)),
        "heads": worker_heads + client.get("s3.HeadBucket", 0),
        "write_bytes": quantity("put", "bytes"),
        "read_bytes": quantity("get", "bytes") + int(result_bytes),
    }


def storage_charge(r):
    """Storage requests and exchange bytes in the two-bucket setup."""
    gets = number(r["gets"])
    express = number(r["express_gets"])
    require(express <= gets, "Exchange GET count exceeds total")
    return (
        (gets - express) * 4e-7
        + number(r["puts"]) * 1.13e-6
        + (express + number(r["heads"])) * 3e-8
        + number(r["write_bytes"]) * 0.0032e-9
        + number(r["read_bytes"]) * 0.0006e-9
    )


def coordination_charge(r):
    return number(r["write_units"]) * 6.25e-7 + number(r["read_units"]) * 1.25e-7


def compute_charge(mib_ms, calls):
    """Sum billed milliseconds times deployed MiB over distinct invocations."""
    return number(mib_ms) / 1024 / 1000 * 1.33334e-5 + number(calls) * 2e-7


def check_requests(cases, choices):
    """Tie each measured request to the corresponding configuration and total bill."""
    from .scope import GOALS, main_records, paper

    trials = unique(main_records("selection-trials", cases), "case", "config", "repeat")
    first = unique(paper("idle"), "choice")
    checked = set()
    for r in paper("request-units"):
        k = r["case"]
        goals = r["goal"].split()
        require(goals and all(g in GOALS for g in goals), (k, "objective"))
        ddb = coordination_charge(r)
        storage = storage_charge(r)
        near(storage, number(r["storage_usd"]), (k, "storage charge"))
        for goal in goals:
            config = choices[k, GOALS[goal]]["config"]
            require(config == r["config"], (k, goal, "meter identity"))
            key = (k, goal, r["repeat"])
            require(key not in checked, (key, "duplicate meter"))
            checked.add(key)
            if r["repeat"] == "idle":
                ref = first[k + goal]
            else:
                ref = trials[k, config, r["repeat"]]
                near(ddb, number(ref["dynamodb_usd"]), key)
                near(number(r["storage_usd"]), number(ref["storage_usd"]), key)
            near(number(r["lambda_usd"]), number(ref["lambda_usd"]), key)
            near(number(r["lambda_usd"]) + storage + ddb, number(ref["usd"]), key)
    require(
        checked == {(k, g, i) for k in cases for g in GOALS for i in ("idle", "1", "2", "3")},
        "Complete first-request and warm billing coverage",
    )
