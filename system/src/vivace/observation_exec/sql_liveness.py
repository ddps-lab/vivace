"""Shared-consumer column liveness for the typed SQL relation DAG."""
from dataclasses import replace
from .sql_types import SQLExpr


def columns(expression):
    result=set()
    def visit(e):
        if not isinstance(e,SQLExpr):return
        if e.op=='column':result.add(e.args[0])
        for child in e.args:visit(child)
    visit(expression)
    return result


def prune(root):
    needs={};nodes={}
    def demand(node,wanted):
        nodes[node.id]=node;wanted=set(wanted)
        previous=needs.setdefault(node.id,set())
        fresh=wanted-previous
        if not fresh and node.id in expanded:return
        previous.update(wanted);expanded.add(node.id)
        a=node.arguments;kind=node.kind;used=set(previous)
        if kind=='project':
            used=set().union(*(columns(e) for n,e in a['expressions'] if n in previous))
        elif kind=='rename':
            used={k for k,v in a['mapping'].items() if v in previous}
        elif kind=='aggregate':
            used=set().union(*(columns(e) for _,e in a['groups']),
                            *(columns(agg.argument) for agg in a['aggregates'] if agg.name in previous))
        elif kind=='filter':used.update(columns(a['predicate']))
        elif kind=='join':used.update(columns(a['predicate']))
        elif kind=='sort':
            for e,_,_ in a['order']:used.update(columns(e))
        elif kind=='distinct':used.update(node.schema)
        elif kind=='period_unnest':used.update(columns(a['expression']))
        elif kind=='temporal_rank':used.update((a['value'],a['identity']))
        elif kind=='native_relation':
            for child in node.inputs:demand(child,child.schema)
            return
        for child in node.inputs:demand(child,used & set(child.schema))
    expanded=set();demand(root,root.schema)
    cache={}
    def build(node):
        if node.id in cache:return cache[node.id]
        wanted=needs[node.id];args=dict(node.arguments)
        if node.kind=='project':args['expressions']=[(n,e) for n,e in args['expressions'] if n in wanted]
        elif node.kind=='rename':args['mapping']={k:v for k,v in args['mapping'].items() if v in wanted}
        elif node.kind=='aggregate':args['aggregates']=[a for a in args['aggregates'] if a.name in wanted]
        cache[node.id]=replace(node,inputs=tuple(build(c) for c in node.inputs),
                                columns=tuple((n,t) for n,t in node.columns if n in wanted),arguments=args)
        return cache[node.id]
    return build(root)
