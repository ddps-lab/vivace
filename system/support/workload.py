"""Inputs for the paper examples. No query names or benchmark constants enter the SQL compiler."""

from pathlib import Path

from vivace.interval_sql import History

QUERIES = Path(__file__).resolve().parents[2] / "queries/vivace"
TPC = ("R1", "R2", "R3a", "R3b", "R4", "R5", "R6", "R7")
SPOT = tuple("S" + str(i) for i in range(1, 10))

TABLES = {
    "orders": History(key="order_id", value="price", attributes={"status": "string", "custkey": "string"}),
    "cust": History(key="customer_id", value="bal"),
    "inventory": History(key="part_supplier", value="stock"),
    "residence": History(key="customer_id", attributes={"nationkey": "number", "original_app_end": "number"}),
    "supply": History(key="part_supplier", change_time="transition_time",
                      attributes={"supplycost": "number", "original_app_start": "number", "original_app_end": "number"}),
}

COHORTS = {
    "aws": [
        '{"InstanceType":"a1.2xlarge","Region":"ap-northeast-1","AZ":"apne1-az2"}',
        '{"InstanceType":"a1.2xlarge","Region":"ap-south-1","AZ":"aps1-az2"}',
        '{"InstanceType":"a1.2xlarge","Region":"ap-northeast-1","AZ":"apne1-az4"}',
        '{"InstanceType":"a1.2xlarge","Region":"ap-south-1","AZ":"aps1-az3"}',
    ],
    "azure": [
        '{"InstanceTier":"Standard","InstanceType":"L32s_v3","Region":"US South Central","AZ":"1"}',
        '{"InstanceTier":"Standard","InstanceType":"L32s_v3","Region":"US South Central","AZ":"2"}',
        '{"InstanceTier":"Standard","InstanceType":"L32s_v3","Region":"US South Central","AZ":"3"}',
        '{"InstanceTier":"Standard","InstanceType":"L64s_v3","Region":"US South Central","AZ":"3"}',
    ],
}


def histories(dataset="aws"):
    measure = {"aws": "SPS", "azure": "Savings"}[dataset]
    return dict(TABLES, spot=History(key="instance_id", group="Region", value="SpotPrice",
                                    attributes={measure: "number"}, dataset=dataset))


def statement(query, dataset="aws", *, window):
    if query not in TPC + SPOT:
        raise ValueError(query)
    start, end = window
    parameters = dict(window_start=start, window_end=end)
    variant = ""
    if query == "R1":
        parameters.update(country=24, current_end=253402214400000000)
    if query in ("S1", "S2", "S3", "S4", "S6"):
        parameters["price"] = 0.05
    if query in ("S2", "S3", "S4"):
        parameters["threshold"] = 3 if dataset == "aws" else 50
        if dataset == "azure":
            variant = "_azure"
    if query == "S6":
        parameters["threshold"] = 100
    if query in ("S7", "S8", "S9"):
        keys = COHORTS[dataset]
        parameters["cohort"] = keys
        if query == "S7":
            parameters.update(reference=keys[0], candidates=keys[1:])
    return (QUERIES / f"{query}{variant}.sql").read_text(), parameters
