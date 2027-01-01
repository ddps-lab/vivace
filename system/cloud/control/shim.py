"""Streaming maximum used in the fixed h16 R3b comparison in Figure 10b.

For the control that completes the final maximum at the root, consume
completed time histories in small groups and keep their maxima.
"""
import boot
READY = False


def patch():
    from concurrent.futures import ThreadPoolExecutor
    from dataclasses import replace
    from fractions import Fraction
    from vivace.observation_exec import ready_merge
    from vivace.observation_exec.algebra import NotAdmitted, Record
    from vivace.observation_exec.codec import header_witnesses
    from vivace.observation_exec.kernels import Message, execute_node, validate_messages
    from vivace.observation_exec.serde import decode
    whole = ready_merge.try_merge_then_leaf

    def require(ok, why):
        if not ok: raise NotAdmitted('STREAM_MAX', why)

    def stream_max(comp, node, store, refs, trace):
        q = comp.query
        if (not node.children or node.cells != comp.layout.universe or q.inputs or [a.rule for a in node.actions] != ['MERGE', 'LIFT', 'FINALIZE']
                or [o.kind for o in q.ops] != ['select', 'at', 'fold'] or (q.ops[1].aggregate, q.ops[1].by, q.ops[2].aggregate, q.ops[2].by) != ('sum', 'all', 'max', 'all')
                or node.actions[1].at != 2 or node.actions[2].at != 2): return None
        child = node.children[0].interface
        if child.prefix != 2 or child.summary is not None or child.deferred: return None
        require(len(refs) == len(node.children), 'child count')

        def one(ref):
            table, h = store.read_table(ref); rec = h['records']
            m = Message(h['owner'], decode(h['cells']), h['query_id'], h['snapshot'], decode(h['interface']), [], header_witnesses(h))
            require(not m.witnesses and not rec.get('has_state') and not rec.get('state_width') and rec['temporal'] and table.height == rec['rows'], 'ready relation only')
            best = None
            if table.height:
                ready_merge.check_scope(table, rec, ready_merge.scope_spans(m.cells, comp.layout.cuts)); value = rec['fields']['value']; require(value['kind'] in ('scaled', 'null'), 'exact scaled numbers')
                if value['kind'] == 'scaled':
                    top = table[value['column']].max(); best = None if top is None else Fraction(int(top), int(value['scale']))
            return m, table.height, best
        with ThreadPoolExecutor(max_workers=min(4, len(refs))) as pool: got = list(pool.map(one, refs))
        validate_messages(replace(node, interface=child, actions=node.actions[:1]), [m for m, _, _ in got], q, comp.layout)
        rows = sum(n for _, n, _ in got); best = max((b for _, _, b in got if b is not None), default=None)
        if trace is not None: trace.update(stream_max_rows=rows, stream_max_objects=len(refs))
        records = [] if not rows else [Record(comp.layout.cuts[0], comp.layout.cuts[-1], {'value': best})]
        return execute_node(comp, replace(node, children=(), actions=node.actions[1:]), initial=(child, records))

    def first(comp, node, store, refs, trace=None, join_inputs=None, **k):
        result = stream_max(comp, node, store, refs, trace) if not k and not join_inputs else None
        return result if result is not None else whole(comp, node, store, refs, trace=trace, join_inputs=join_inputs, **k)
    ready_merge.try_merge_then_leaf = first


def handler(event, context):
    global READY
    if not READY: patch(); READY = True
    return boot.handler(event, context)
