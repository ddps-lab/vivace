"""Plan a registered configuration with relocated object URIs. Submission requires --submit."""

import argparse
import csv
import json
from pathlib import Path
import sys
from time import perf_counter

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from cloud import session
from cloud.configure import configure
from support.case_catalog import BASE, bind, from_csv, catalogs
from evaluation.inventory import check_inputs
from evaluation.scope import workload, case_ids
from support.locations import sources, cloud, relative
from support.planning_checks import fingerprint
from reproduction.common import require, unique
from support.result_check import verify


def files(target, records):
    rows = {}
    locations = cloud(target, records)
    for item in records:
        uri = locations[item["uri"]]
        _, key = uri.removeprefix("s3://").split("/", 1)
        entry = dict(
            local_file=relative(item["name"]),
            key=key,
            bytes=int(item["bytes"]),
            sha256=item["sha256"],
            etag=item["etag"],
            part_mib=16 if "-" in item["etag"] else 0,
        )
        require(rows.setdefault(key, entry) == entry, "Inconsistent source metadata")
    return list(rows.values())


def validate_inputs(client, bucket, objects):
    for item in objects:
        res = client.head_object(Bucket=bucket, Key=item["key"])
        require(
            res["ContentLength"] == item["bytes"] and res["ETag"] == item["etag"],
            f"File length or ETag differs for {item['key']}. Use the registered encoding and upload parts.",
        )


def planned(target, k, catalog, doc, expected, g):
    selected = session.select(doc, catalog.store, catalog.registered, catalog.paths, g)
    runtime, graph = session.prepare(selected, target)
    validate_graph(k, g, graph, expected)
    return selected, graph


def validate_graph(k, g, graph, expected):
    require(
        graph["plan_id"] == expected["plan"]
        and fingerprint(graph["node_memory_mb"]) == expected["memory_hash"],
        (k, g, "deployment changed the selection"),
    )
    blobs = [json.dumps(graph, default=str).encode(), *getattr(graph, "parts", {}).values()]
    require(all(b".invalid/" not in b for b in blobs), (k, "unbound source URI"))


def run(target, keys, goal, manifest, submit, out, repetitions):
    cases = workload()
    check_inputs()
    client, _ = configure(target)
    require(
        not submit or (len(keys) == 1 and out and "ACCOUNT_ID" not in target["queue_url"]),
        "Submission needs a real deployment, one configuration and a new private receipt file",
    )
    objects = sources([cases[k] for k in keys])
    locations = cloud(target, objects)
    inputs = files(target, objects)
    if manifest:
        with manifest.open("x", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(inputs[0]), lineterminator="\n")
            writer.writeheader()
            writer.writerows(inputs)
    if not submit:
        from support.offline import install

        install()
        print(
            f"Offline preview · {len(inputs)} source objects · {sum(r['bytes'] for r in inputs):,} bytes"
        )
    settings = unique(from_csv("query-bindings.csv"), "case")
    for k, catalog, doc, refs, query in catalogs(BASE / "catalog", keys, objects=locations):
        ref = refs[k + goal]
        candidate, graph = planned(target, k, catalog, doc, ref, goal)
        print(
            f"{k} {query} {goal} · plan {graph['plan_id']} · {ref['shape']} · {ref['tiers']} MiB",
            flush=True,
        )
        if not submit:
            continue
        import boto3

        aws = boto3.Session(region_name=client["region"])
        validate_inputs(aws.client("s3"), target["source_bucket"], inputs)
        with out.open("x", encoding="utf-8") as stream:
            for trial in range(1, 6):
                start = perf_counter()
                doc = bind(catalog, k, settings[k])
                candidate = session.select(doc, catalog.store, catalog.registered, catalog.paths, goal)
                _, prepared = session.prepare(candidate, target)
                elapsed = perf_counter() - start
                validate_graph(k, goal, prepared, ref)
                stream.write(
                    json.dumps(dict(case=k, goal=goal, phase="prepare", trial=trial, seconds=elapsed))
                    + "\n"
                )
            stream.flush()
            for trial in range(repetitions + 1):
                result, receipt = session.execute(candidate, target, aws)
                n, h = verify(cases[k], result)
                record = dict(
                    case=k,
                    goal=goal,
                    trial=trial,
                    phase="first" if not trial else "repeat",
                    runtime_mode=receipt["runtime_mode"],
                    job_id=receipt["job_id"],
                    plan=receipt["plan"],
                    execution_s=receipt["table_ready_s"],
                    graph_s=receipt["graph_s"],
                    usage=receipt["usage"],
                    resent=receipt["resent"],
                    canonical_rows=n,
                    sha256=h,
                )
                stream.write(json.dumps(record) + "\n")
                stream.flush()
                print(f"Trial {trial} · {n:,} rows matched · {record['execution_s']:.3f} s", flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--config", type=Path, default=HERE / "deployment.example.json")
    cli.add_argument("--cases", nargs="+", metavar="CASE", default=["q69"])
    cli.add_argument("--goal", choices=("L", "C"), default="L")
    cli.add_argument("--manifest", type=Path, help="Write a file inventory to a new CSV")
    cli.add_argument(
        "--submit",
        action="store_true",
        help="Run billable AWS jobs for one configuration on the configured deployment",
    )
    cli.add_argument("--out", type=Path, help="New private JSONL file for submitted jobs")
    cli.add_argument(
        "--repeats",
        type=int,
        default=0,
        help="Additional executions after the first. Use 3 for a short study",
    )
    args = cli.parse_args()
    if args.repeats < 0 or (not args.submit and (args.repeats or args.out)):
        cli.error("Use a nonnegative repeat count and supply --out or --repeats only with --submit")
    for f in (args.manifest, args.out):
        if f and (f.exists() or not f.parent.is_dir()):
            cli.error("Use a new file in an existing directory")
    if args.submit and (
        not args.out or args.config.resolve() == (HERE / "deployment.example.json").resolve()
    ):
        cli.error("Provide your own --config and --out for a billable run")
    run(
        json.loads(args.config.read_bytes()),
        case_ids(args.cases),
        args.goal,
        args.manifest,
        args.submit,
        args.out,
        args.repeats,
    )
