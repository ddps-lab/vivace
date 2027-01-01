"""Matched 2000–2009 transitions for Table 6. The short window is calendar 2005."""

from hashlib import sha256
from statistics import fmean
from reproduction.common import ROOT, digest, end_to_end, group, med, read, require, unique
from .scope import paper, repeats

GROUPS = (("R3a", "R3b"), ("R1", "R2", "R4", "R7"), ("R5", "R6"))


def paired():
    meta = unique(paper("layout-plans"), "name")
    ath = group(paper("layout-athena"), "name", "form")
    answers = unique(paper("layout-answers"), "match")
    require(len(answers) == 28, "Layout answer inventory")
    prep = group(paper("layout-preparation"), "name")
    execs = group(paper("layout-execution"), "name")
    require(
        len(meta) == 56 and meta.keys() == prep.keys() == execs.keys() and len(ath) == 80,
        "layout population",
    )
    rows = []
    for name, p in meta.items():
        digest(p["graph"])
        digest(p["memory"])
        require(sum(int(v) for v in p["stages"].split("+")) == int(p["workers"]), name)
        q = p["query"]
        ref = answers["_".join((p["scale"], p["window"], q))]
        digest(ref["canonical"])
        require(p["rows"] == ref["rows"], (name, "answer count"))
        forms = ["base", "time"] if q in ("R3a", "R3b", "R6") else ["base"]
        values = {}
        for form in forms:
            runs = ath[name, form]
            repeats(runs, field="trial")
            src = (ROOT / "queries/layouts" / (name + "-" + form + ".sql")).read_bytes()
            require({r["sql_sha256"] for r in runs} == {sha256(src).hexdigest()}, f"{name} {form} SQL")
            values[form] = med(runs, "seconds")
        repeats(prep[name], 5, field="trial")
        repeats(execs[name], field="trial")
        require(
            all(
                t["answer"] in ("direct", "stored-digest")
                and int(t["prior_calls_min"]) > 0
                and t["result_rows"] == p["rows"]
                for t in execs[name]
            ),
            (name, "warm answer check"),
        )
        planning = med(prep[name], "preparation_s")
        seconds = med(execs[name], "execution_s")
        rows.append(
            dict(
                name=name,
                scale=p["scale"].split("_")[0],
                query=q,
                window=p["window"],
                layout=p["layout"],
                base_s=values["base"],
                time_s=values.get("time", ""),
                best_s=min(values.values()),
                prep_s=planning,
                execution_s=seconds,
                vivace_s=end_to_end(planning, seconds),
                plan=p["plan"],
                stages=p["stages"],
            )
        )
    table = []
    for queries in GROUPS:
        row = dict(queries=", ".join(queries))
        for layout in ("key", "yearly"):
            sub = [
                r
                for r in rows
                if r["layout"] == layout and r["window"] == "decade" and r["query"] in queries
            ]
            require(len(sub) == 2 * len(queries), (layout, queries))
            for metric in ("base_s", "best_s", "vivace_s"):
                row[layout + "_" + metric] = fmean(x[metric] for x in sub)
        table.append(row)
    pairs = []
    for (scale, q, win), items in group(rows, "scale", "query", "window").items():
        match = unique(items, "layout")
        a, b = (match[z]["vivace_s"] for z in ("key", "yearly"))
        pairs.append(
            dict(scale=scale, query=q, window=win, key_s=a, yearly_s=b, yearly_saving_pct=100 * (1 - b / a))
        )
    require(len(pairs) == 28 and sum(r["window"] == "year" for r in pairs) == 12, "window coverage")
    return table, rows, pairs


def amplification():
    """Sum each distinct relation once. R1 and R7 contribute only to the storage comparison."""
    lengths = unique(paper("history-lengths"), "name")
    files = unique([r for r in read("inventory") if r["scope"] == "original"], "name")
    copies = group(paper("yearly-files"), "scale", "relation")
    out = []
    for scale in ("h4_m40", "h8_m80"):
        raw = count = positive = valid = key_bytes = year_bytes = 0
        for (s, rel), pieces in copies.items():
            if s != scale:
                continue
            name = f"{s}/state/{rel}.parquet"
            years = unique(pieces, "year")
            app = "_app_" in rel
            require(
                set(map(int, years)) == set(range(1992, 2011) if app else range(2000, 2010)),
                (scale, rel, "years"),
            )
            for piece in pieces:
                digest(piece["sha256"])
            key_bytes += int(files[name]["bytes"])
            year_bytes += sum(int(t["bytes"]) for t in pieces)
            if not app:
                raw += int(files[name]["rows"])
                count += sum(int(t["rows"]) for t in pieces)
                positive += int(lengths[name]["rows_2005"])
                valid += int(years["2005"]["rows"])
        out.append(
            dict(
                scale=scale.split("_")[0],
                original_rows=raw,
                yearly_rows=count,
                rows_multiplier=count / raw,
                kept_2005=positive,
                valid_2005=valid,
                read_multiplier=positive / valid,
                original_bytes=key_bytes,
                yearly_bytes=year_bytes,
                storage_multiplier=year_bytes / key_bytes,
            )
        )
    return out
