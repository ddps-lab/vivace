"""Per-task memory, idle requests, hourly charges and simultaneous arrivals."""

from statistics import fmean, median

from reproduction.common import (
    end_to_end,
    group,
    med,
    near,
    number,
    require,
    total,
    unique,
)

from .scope import GOALS, identity, paper


def memory(cases, choices):
    estimates = unique(paper("estimates"), "case")
    runs = group(paper("task-memory"), "case", "goal", "repeat")
    idle = unique(paper("idle"), "choice")
    require(len(runs) == 336 + 116 and estimates.keys() == cases.keys(), "RSS inventory")
    seen, detail = set(), []
    for k, case in cases.items():
        est = estimates[k]
        require(est["config"] == choices[k, GOALS["L"]]["config"], (k, "different L plan"))
        timed = case["query"] in ("R3a", "R3b", "R6", "S6", "S7", "S8", "S9")
        require(int(est["by_time"]) == timed, (k, "time scope"))
        shared = choices[k, GOALS["L"]]["config"] == choices[k, GOALS["C"]]["config"]
        frac = []
        for goal, pct in GOALS.items():
            anchor = idle[k + goal]
            cold = unique(runs[k, goal, "idle"], "task")
            seen.add((k, goal, "idle"))
            require(len(cold) == int(anchor["tasks"]), (k, goal, "idle task count"))
            require(
                sum(int(r["prior_calls"]) == 0 for r in cold.values())
                == int(anchor["unused_task_processes"]),
                (k, goal, "process history"),
            )
            warm = []
            for rep in ("1", "2", "3"):
                key = k, "L C" if shared else goal, rep
                seen.add(key)
                workers = unique(runs[key], "task")
                require(cold.keys() == workers.keys(), (k, goal, "tasks changed after idle"))
                for task, r in workers.items():
                    require(
                        r["config"] == cold[task]["config"] == choices[k, pct]["config"]
                        and r["assigned_mib"] == cold[task]["assigned_mib"],
                        (k, goal, task, "allocation"),
                    )
                    require(
                        int(r["prior_calls"]) > 0 and number(r["peak_kib"]) >= number(r["start_kib"]),
                        (key, task),
                    )
                    frac.append(number(r["peak_kib"]) / (1024 * number(r["deployed_mib"])))
                warm.extend(workers.values())
            if goal == "L":
                peak = max(warm, key=lambda t: int(t["peak_kib"]))
                warm_gib = number(peak["peak_kib"]) / 2**20
                entry = number(peak["start_kib"]) / 2**20
                idle_gib = max(number(r["peak_kib"]) for r in cold.values()) / 2**20
        hist = number(est["histogram_gib"])
        footer = number(est["footer_gib"])
        detail.append(
            dict(
                **identity(case),
                by_time=int(timed),
                histogram_gib=hist,
                footer_gib=footer,
                warm_gib=warm_gib,
                warm_task=peak["task"],
                entry_gib=entry,
                idle_gib=idle_gib,
                histogram_ratio=hist / warm_gib,
                footer_ratio=footer / warm_gib,
                footer_admits_fixed=int(est["footer_admits_fixed"]),
                footer_admits_any=int(est["footer_admits_any"]),
                max_deployed_fraction_LC=max(frac),
            )
        )
    require(seen == runs.keys(), "Unused worker records")
    summary = []
    for flag, rows in sorted(group(detail, "by_time").items()):
        lower = [r for r in rows if r["warm_gib"] > r["histogram_gib"]]
        summary.append(
            dict(
                by_time=flag,
                cases=len(rows),
                median_histogram=med(rows, "histogram_ratio"),
                median_footer=med(rows, "footer_ratio"),
                min_histogram=min(r["histogram_ratio"] for r in rows),
                warm_under=len(lower),
                entry_already_higher=sum(r["entry_gib"] > r["histogram_gib"] for r in lower),
                after_idle_under=sum(r["idle_gib"] > r["histogram_gib"] for r in rows),
                footer_over_9=sum(r["footer_gib"] > 9 for r in rows),
                footer_fixed_rejected=sum(1 - r["footer_admits_fixed"] for r in rows),
                footer_no_candidate=sum(1 - r["footer_admits_any"] for r in rows),
                max_deployed_fraction_LC=max(r["max_deployed_fraction_LC"] for r in rows),
            )
        )
    return summary, detail


def inactivity(cases, choices, warm):
    records = unique(paper("idle"), "choice")
    detail, summary = [], []
    for row in warm:
        k = row["case"]
        for goal, pct in GOALS.items():
            run = records[k + goal]
            require(
                all(choices[k, pct][f] == run[f] for f in ("plan", "memory_hash", "delivery", "tiers")),
                (k, goal, "idle graph"),
            )
            require(
                run["answer"] in ("whole answer", "fingerprint")
                and int(run["missing_reports"]) == 0
                and run["tasks"] == run["reported_tasks"],
                (k, goal, "idle receipt"),
            )
            first = int(run["stages"].split("+")[0])
            require(
                first == int(run["first_stage_starts"]) and int(run["elapsed_lower_s"]) >= 39600,
                (k, goal, "11 hours, first stage"),
            )
            elapsed = end_to_end(number(run["preparation_s"]), number(run["execution_s"]))
            near(elapsed, number(run["first_run_s"]), (k, goal, "first-run latency"))
            detail.append(
                dict(
                    **identity(cases[k]),
                    goal=goal,
                    initial_starts=first,
                    tasks=int(run["tasks"]),
                    unused=int(run["unused_task_processes"]),
                    first_s=elapsed,
                    first_cents=100 * number(run["usd"]),
                    warm_s=row[goal + "_total_s"],
                    warm_cents=row[goal + "_cents"],
                    athena_s=row["athena_s"],
                    athena_cents=row["athena_cents"],
                )
            )
    for goal, items in group(detail, "goal").items():
        summary.append(
            dict(
                goal=goal,
                cases=len(items),
                median_warm_s=med(items, "warm_s"),
                median_first_s=med(items, "first_s"),
                median_athena_s=med(items, "athena_s"),
                faster_after_idle=sum(r["first_s"] < r["athena_s"] for r in items),
                warm_cents=total(items, "warm_cents"),
                first_cents=total(items, "first_cents"),
                athena_cents=total(items, "athena_cents"),
                first_stage_starts=int(total(items, "initial_starts")),
                tasks=int(total(items, "tasks")),
                unused=int(total(items, "unused")),
            )
        )
    return summary, detail


def frequency(warm, hourly=0.384):
    output = []
    for label, items in group(warm, "workload").items():
        for name, col in (("Athena Best", "athena_cents"), ("Vivace L", "L_cents"), ("Vivace C", "C_cents")):
            mean = fmean(r[col] for r in items)
            output.append(
                dict(
                    workload=label,
                    engine=name,
                    hourly_usd=hourly,
                    mean_cents=mean,
                    queries_per_hour=hourly * 100 / mean,
                )
            )
    return output


def bursts():
    batches = group(paper("bursts"), "engine", "queries", "batch")
    output, detail = [], []
    for n in (1, 2, 4, 8):
        values = {"queries": n}
        for engine in ("DuckDB", "Athena", "Vivace L", "Vivace C"):
            execution, full = [], []
            for trial in (1, 2, 3):
                runs = batches[engine, str(n), str(trial)]
                require(
                    {int(r["slot"]) for r in runs} == set(range(n)) and len(runs) == n, (engine, n, trial)
                )
                execution.append(med(runs, "execution_s"))
                if engine in ("Vivace L", "Vivace C"):
                    # Omit the artificial synchronization barrier. Pair times
                    # inside each query before taking the batch median.
                    full.append(median(number(x["execution_s"]) + number(x["preparation_s"]) for x in runs))
                detail.append(
                    dict(
                        queries=n,
                        engine=engine,
                        batch=trial,
                        execution_s=execution[-1],
                        total_s=full[-1] if full else "",
                    )
                )
            key = engine.replace(" ", "_")
            values[key + "_s"] = median(execution)
            if full:
                values[key + "_total_s"] = median(full)
        output.append(values)
    require(len(batches) == 48, "Concurrency batches")
    return output, detail
