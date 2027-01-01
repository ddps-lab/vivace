"""Build the graph of a time exchange from the derivation the planner has made.

`time_exchange_async.graph_for` takes a plan from anywhere, so it derives the exchange again: it refines the layout and
its sources (with two validations and two digests over all records), searches the plans of the refined layout, and
compiles the prefix plan of every producer.  The planner has made the same objects for the plan it selected
(`exchange.exchange_proof`), and every producer has the interface and the steps of the family's representative.
`known(candidate)` hands these to the builder for one graph; the nodes of the graph, which repeat few interfaces and
step lists, are written with each of them encoded once.  The graph is the same to the byte.
"""
from contextlib import contextmanager

PRODUCER = '_exchange_producer'         # on the root plan of a selected exchange: the producer node of its representative


def attach(root, producer):
    root.__dict__[PRODUCER] = producer


@contextmanager
def known(candidate):
    """While open, the exchange graph of `candidate` is built from what the planner knows of it."""
    root = getattr(candidate, 'plan', None)
    producer = getattr(root, '__dict__', {}).get(PRODUCER)
    if producer is None or not (candidate.execution or {}).get('exchange_time'):
        yield
        return
    from vivace.observation_exec import time_exchange_async as builder
    names = ('graph_for', 'derive', '_encode_stages')
    kept = {name: getattr(builder, name) for name in names}
    given = {}                      # the arguments of the graph being built: the refined layout and its sources

    def graph_for(compilation, plan, source_manifest, contract, **options):
        given.update(compilation=compilation, sources=source_manifest['sources'])
        return kept['graph_for'](compilation, plan, source_manifest, contract, **options)

    def derive(compilation, sources, parts, plan=None, payload='state', completion='reducer'):
        if plan is not root or payload != 'state' or completion != 'reducer':
            return kept['derive'](compilation, sources, parts, plan, payload=payload, completion=completion)
        return [proof(compilation.layout, given['compilation'], given['sources'], root, producer)]
    builder.graph_for, builder.derive, builder._encode_stages = graph_for, derive, Nodes().stages
    try:
        yield
    finally:
        for name, value in kept.items():
            setattr(builder, name, value)


def proof(original, compilation, refined, root, producer):
    """What `time_exchange.derive` returns for the plan: (compilation, root, refined sources, producers, routes, parents)."""
    from vivace.observation_exec.planner import Plan
    from vivace.observation_exec.runtime_common import leaf_nodes
    tiles = {tile.name: tile for tile in original.tiles}
    parents = {name: name.rsplit('/time/', 1)[0] for name in refined}
    routes = {leaf.node: 'exchange/' + parents[leaf.sources[0]] for leaf in leaf_nodes(root)}
    producers = {}
    for name in routes.values():                # in the order of the slices, each producer once
        if name not in producers:
            tile = tiles[name[len('exchange/'):]]
            producers[name] = Plan(name, tile.cells, producer.interface, (), producer.actions, producer.schedule_score,
                                   (tile.name,))
    return compilation, root, refined, producers, routes, parents


class Nodes:
    """`serde.encode` of plan nodes, with the wire form of a shared interface or step list made once."""

    def __init__(self):
        from vivace.observation_exec.serde import encode
        self.encode, self.known, self.bodies = encode, {}, {}

    def shared(self, value):
        found = self.known.get(id(value))
        if found is None:
            found = self.known[id(value)] = (value, self.encode(value))
        return found[1]

    def node(self, value):
        from vivace.observation_exec.planner import Plan
        if type(value) is not Plan:
            return self.encode(value)
        done = self.bodies.get(id(value))
        if done is None:
            cells = {'$set': [{'$tuple': list(cell)} for cell in sorted(value.cells, key=repr)]}
            done = self.bodies[id(value)] = {
                '$type': 'Plan', 'node': value.node, 'cells': cells, 'interface': self.shared(value.interface),
                'children': {'$tuple': [self.node(child) for child in value.children]},
                'actions': self.shared(value.actions), 'schedule_score': value.schedule_score,
                'sources': {'$tuple': list(value.sources)}}
        return done

    def stages(self, stages):
        return {stage: [self.node(node) for node in nodes] for stage, nodes in stages.items()}
