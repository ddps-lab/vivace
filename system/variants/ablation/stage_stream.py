"""Stream the final scalar aggregation or the receiving side of an interval exchange.
Only active when the next operation can consume independently completed child messages.
"""

from dataclasses import replace
from fractions import Fraction
from pathlib import Path
import ctypes as ct
import polars as pl
from .algebra import NotAdmitted, Record
from .codec import header_witnesses
from .kernels import Message, validate_messages, execute_node, rank_rows
from .planner import Interface
from .serde import decode
from .ready_merge import check_scope, scope_spans, ColumnarReady
from . import scalar_kernels


def ensure(ok, msg):
    if not ok:
        raise NotAdmitted("STREAMED_RECEIVE", msg)


LIB = None


def library():
    global LIB
    if LIB is not None:
        return LIB
    lib = ct.CDLL(str(Path(__file__).with_name("delta.so")))
    ptr = ct.c_void_p
    lib.create_accumulator.restype = ptr
    lib.free_accumulator.argtypes = [ptr]
    lib.free_accumulator.restype = None
    lib.points.argtypes = [ptr]
    lib.points.restype = ct.c_uint64
    lib.ingest.argtypes = [ptr, ptr, ptr, ptr, ct.c_uint64]
    lib.ingest.restype = ct.c_int
    lib.finish_max.argtypes = [ptr, ct.POINTER(ct.c_int64)]
    lib.finish_max.restype = ct.c_int
    LIB = lib
    return lib


def receiver(comp, node):
    if (
        not node.children
        or node.children[0].interface.summary is not None
        or node.children[0].interface.deferred
    ):
        return None
    ops = comp.query.ops
    j = len(ops) - 1
    o = ops[j]
    pos = node.children[0].interface.prefix
    rules = tuple(a.rule for a in node.actions)
    if (
        rules == ("MERGE", "LIFT", "FINALIZE", "LIFT")
        and pos == j - 1
        and o.kind == "fold"
        and o.aggregate == "max"
        and o.by == "all"
        and ops[pos].kind == "at"
        and ops[pos].aggregate in ("count_all", "sum")
        and ops[pos].by == "all"
    ):
        ensure(
            node.actions[1].at == pos
            and node.actions[-1].at == j
            and node.interface.summary == node.actions[-1].summary,
            "time receiver program",
        )
        ensure(
            node.actions[1].summary == node.actions[2].summary
            and node.actions[1].summary in comp.analysis.summaries[pos],
            "time aggregation state",
        )
        ensure(
            {a for a, _ in node.cells} == {a for a, _ in comp.layout.universe}
            and len({b for _, b in node.cells}) == 1,
            "time completion domain",
        )
        return "interval"
    if rules != ("MERGE", "LIFT", "FINALIZE") or pos != j or node.cells != comp.layout.universe or not j:
        return None
    if (
        o.kind == "fold"
        and o.by == "all"
        and o.aggregate == "max"
        and ops[j - 1].kind == "at"
        and ops[j - 1].by == "all"
    ):
        return "maximum"
    if (
        o.kind == "reduce"
        and o.aggregate == "count"
        and o.by == "all"
        and ops[j - 1].kind == "fold"
        and ops[j - 1].by == "key"
    ):
        return "count"
    if o.kind == "rank" and o.by == "all" and ops[0].kind == "fold" and ops[0].by == "key":
        return "topk"
    if (
        o.kind == "reduce"
        and o.aggregate == "mean"
        and o.by == "all"
        and ops[j - 1].kind == "fold"
        and ops[j - 1].by == "key"
    ):
        return "mean"
    return None


def column(t, desc, name):
    f = desc["fields"][name]
    ensure(f["kind"] == "scaled" and int(f["scale"]) > 0, "expected scaled " + name)
    v = t[f["column"]]
    ensure(not v.null_count(), "unexpected null " + name)
    return v, int(f["scale"])


def ready(comp, node, store, refs, trace):
    mode = receiver(comp, node)
    if not mode:
        return None
    q = comp.query
    spec = comp.layout
    child = node.children[0].interface
    ensure(len(refs) == len(node.children), "one message per producer")
    j = len(q.ops) - 1
    op = q.ops[j]
    summary = node.actions[-1].summary
    ensure(summary in comp.analysis.summaries[j] and summary.at == j, "final state")
    count = 0
    rows = 0
    largest = 0
    best = None
    scale = None
    unit = None
    times = 0
    top = []
    messages = []
    total = Fraction(0)
    if mode == "interval":
        lib = library()
        acc = lib.create_accumulator()
        ensure(acc, "delta allocation")

    def consume(ref):
        nonlocal count, rows, largest, best, scale, unit, top, total
        t, h = store.read_table(ref)
        desc = h["records"]
        msg = Message(
            h["owner"],
            decode(h["cells"]),
            h["query_id"],
            h["snapshot"],
            decode(h["interface"]),
            [],
            header_witnesses(h),
        )
        ensure(
            not msg.witnesses
            and not desc.get("has_state")
            and not desc.get("state_width")
            and t.height == desc["rows"],
            "expected ready rows",
        )
        ensure(msg.interface == child, "mixed interfaces")
        messages.append(msg)
        rows += t.height
        largest = max(largest, t.height)
        if not t.height:
            return
        if mode in ("maximum", "interval"):
            ensure(desc["temporal"], "expected timeline")
            check_scope(t, desc, scope_spans(msg.cells, spec.cuts))
        else:
            ensure(not desc["temporal"], "expected scalars")
        if mode == "interval":
            a, u = column(t, desc, "$from")
            b, w = column(t, desc, "$to")
            ensure(u == w and (unit is None or unit == u), "time scale")
            unit = u
            if q.ops[j - 1].aggregate == "count_all":
                v = pl.repeat(1, t.height, dtype=pl.Int64, eager=True)
                d = 1
            else:
                v, d = column(t, desc, "value")
            ensure(scale is None or scale == d, "value scale")
            scale = d
            # Arrow primitive buffers share the original columns. The arrays stay live
            # until ingest returns, and no reference to this message survives consume.
            cols = [ser.cast(pl.Int64, strict=True).rechunk().to_arrow() for ser in (a, b, v)]
            addr = [c.buffers()[1].address + c.offset * 8 for c in cols]
            ensure(
                lib.ingest(acc, *addr, t.height) == 1,
                "invalid interval or exact integer overflow",
            )
        elif mode == "maximum":
            f = desc["fields"]["value"]
            ensure(f["kind"] in ("scaled", "null"), "max numeric")
            if f["kind"] == "scaled":
                v = t[f["column"]].max()
                if v is not None:
                    part = Fraction(int(v), int(f["scale"]))
                    if best is None or part > best:
                        best = part
        elif mode == "count":
            v, d = column(t, desc, "value")
            count += len(v)
        elif mode == "mean":
            v, d = column(t, desc, "value")
            total += Fraction(int(v.cast(pl.Int128).sum()), d)
            count += len(v)
        elif mode == "topk":
            partial = scalar_kernels._rank(comp, node, ColumnarReady(t, desc), summary, complete=False)
            ensure(partial is not None, "exact key rank")
            top = rank_rows(top + list(partial.records), "value", "key", op.k, op.descending)

    try:
        for ref in refs:
            consume(ref)
        validate_messages(replace(node, interface=child, actions=node.actions[:1]), messages, q, spec)
        if mode == "interval":
            v = ct.c_int64()
            times = lib.points(acc)
            state = lib.finish_max(acc, ct.byref(v))
            ensure(state in (0, 1), "time sweep")
            best = Fraction(v.value, scale) if state == 1 else None
    finally:
        if mode == "interval":
            lib.free_accumulator(acc)
    if trace is not None:
        trace.update(
            streaming_role=mode,
            streaming_parts=len(refs),
            streaming_largest_rows=largest,
            ready_union_rows=rows,
            streaming_distinct_times=times,
        )
    if mode in ("interval", "maximum"):
        span = scope_spans(node.cells, spec.cuts)[0]
        rec = [Record(span[0], span[1], {"value": best})] if rows else []
        actions = node.actions[-1:] if mode == "interval" else node.actions[1:]
        return execute_node(
            comp,
            replace(node, children=(), actions=actions),
            initial=(Interface(j), rec),
        )
    if mode == "topk":
        return execute_node(
            comp,
            replace(node, children=(), actions=node.actions[1:]),
            initial=(child, top),
        )
    if mode in ("mean", "count"):
        state = (
            summary.lift(q, total / count if mode == "mean" else 1, count)
            if count
            else summary.combine(q, [])
        )
        rec = Record(None, None, {"__state__": state})
        return execute_node(
            comp,
            replace(node, children=(), actions=node.actions[-1:]),
            initial=(Interface(summary.end, summary), [rec]),
        )
