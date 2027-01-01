"""The case field identifies one experimental configuration across queries, plans and runs."""

from itertools import product

from reproduction.common import read, require, unique

ORDERS = ("R1", "R2", "R3a", "R3b", "R4", "R5", "R6", "R7")
PRICES = tuple(f"S{i}" for i in range(1, 10))
SCALES = ("h1", "h2", "h4", "h8", "h16")
PROVIDERS = ("AWS", "Azure")
# The candidate sample and the reported decisions use separate rules.
SAMPLING_GOALS = {"L": 10, "C": 100}
GOALS = {"L": 15, "C": 100}
BUDGETS = (0, 5, 10, 15, 25, 50, 75, 100, 150, 200)


def workload():
    """Table 4. R1 and R7 use full histories. Layout controls have their own clocks."""
    rows = unique(read("cases"), "source", "query", "window", "dataset")
    selected = {}
    for source, query in product(SCALES, ORDERS):
        window = "full" if query in ("R1", "R7") else "10 y"
        row = rows[source, query, window, "TPC-BiH"]
        selected[row["case"]] = row
    for source, query in product(PROVIDERS, PRICES):
        window = "33 mo" if source == "AWS" else "1 y"
        row = rows[source, query, window, "SpotLake"]
        selected[row["case"]] = row
    require(len(selected) == 58, "Table 4 configurations")
    return selected


def main_records(name, cases, field="case"):
    """Restrict a registration or experiment log to the main comparison."""
    return [r for r in read(name) if r[field][:3] in cases]


def paper(name):
    return read(name)


def identity(case):
    return {k: case[k] for k in ("case", "source", "query")}


def repeats(rows, n=3, field="repeat"):
    require(
        sorted(int(r[field]) for r in rows) == list(range(1, n + 1)),
        f"Expected {n} distinct repetitions for {rows[:1]}",
    )


def ratio(a, b):
    return 100 * (a / b - 1)


def case_ids(tokens):
    """Expand stable IDs, whole sources and human-readable names such as h16/R3b."""
    cases = workload()
    requested = []
    for token in tokens:
        choice = token.lower()
        matches = [
            k
            for k, c in cases.items()
            if choice in ("all", k, c["source"].lower(), f"{c['source']}/{c['query']}".lower())
        ]
        require(matches, f"Unknown configuration {token!r}. Try h16/R3b, AWS/S6, h1, q36 or all.")
        requested.extend(matches)
    require(requested and len(requested) == len(set(requested)), "Choose configurations without duplicates")
    return requested
