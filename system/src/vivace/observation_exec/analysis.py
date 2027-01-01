"""Whole-query demand is an executable planner input, not explain-only data."""

from __future__ import annotations
from dataclasses import dataclass, replace
from fractions import Fraction as F

from .algebra import (
    AGGREGATES,
    HISTORY,
    Expr,
    Query,
    Summary,
    field,
    expr,
    infer,
    input_schemas,
    infer_ops,
    join_parts,
    join_variant,
)
from .symbolic import (
    Projection,
    UnsupportedSymbolic,
    derive,
    substitute,
    threshold_cuts,
)

POINTWISE = {"map", "select", "extend", "project"}


def decoder(aggregate):
    if aggregate not in AGGREGATES:
        raise UnsupportedSymbolic(aggregate)
    return dict(AGGREGATES[aggregate].contract.outputs)


def demands(query, schemas):
    env = input_schemas(query) if query.inputs else None
    return demands_ops(query.ops, schemas, set(schemas[-1].fields), env)[0]


def input_demands(query, live):
    """Backward field demand of every declared input, keyed by input name.

    Each join reports the right-side fields it reads; those demands flow into
    the referenced input's own pipeline in dependency order. The result maps
    an input name to its per-prefix live sets, so a reader can project each
    co-located relation to the fields its consumers use.
    """
    env = input_schemas(query)
    inputs = {inp.name: inp for inp in query.inputs}
    pipelines = {HISTORY: ((), (env[HISTORY],))}
    for inp in query.inputs:
        source = env[inp.source] if inp.source else env[inp.name]
        pipelines[inp.name] = (inp.ops, infer_ops(inp.ops, source, env)[0] if inp.source else (source,))
    needs = {name: set() for name in pipelines}
    pending = dict(inputs)
    schemas = infer(query)[0]
    external = demands_ops(query.ops, schemas, set(schemas[-1].fields), env)[1]
    for name, fields in external.items():
        needs[name] |= fields
    # Inputs are acyclic; consume in reverse dependency order.
    resolved = {}
    while pending:
        for name, inp in list(pending.items()):
            dependents = [
                other for other in pending.values()
                if other.name != name and (
                    other.source == name
                    or any(op.kind == "aligned_join" and op.columns[0] == name for op in other.ops)
                )
            ]
            if dependents:
                continue
            ops, schemas = pipelines[name]
            final = needs[name] | ({schemas[-1].identity} if schemas[-1].identity != "all" else set())
            live, downstream = demands_ops(ops, schemas, final, env)
            resolved[name] = live
            if inp.source:
                needs[inp.source] |= set(live[0])
            for other, fields in downstream.items():
                needs[other] |= fields
            del pending[name]
            break
        else:
            if pending:
                raise ValueError("Cyclic inputs")
    resolved[HISTORY] = (frozenset(needs[HISTORY] | {"key"}),)
    return resolved


def demands_ops(ops, schemas, final, env=None):
    """Return per-prefix live sets and the fields demanded from join inputs."""
    env = env or {}
    external = {}
    live = [set() for _ in schemas]
    live[-1] = set(final)
    for i in reversed(range(len(ops))):
        op = ops[i]
        need = set(live[i + 1])
        if op.kind == "map":
            live[i] = (need - {"value"}) | (
                op.expression.fields() if "value" in need else set()
            )
        elif op.kind == "select":
            live[i] = need | op.expression.fields()
        elif op.kind == "extend":
            assigned = dict(op.assignments)
            live[i] = need - assigned.keys()
            for name in need & assigned.keys():
                live[i] |= assigned[name].fields()
        elif op.kind == "project":
            live[i] = need
        elif op.kind == "transition":
            # Every F coordinate determines whether an event exists, even
            # when the continuation drops that coordinate from its payload.
            live[i] = set(op.fields) | ({schemas[i].identity} if schemas[i].identity != 'all' else set())
        elif op.kind == "lookup":
            live[i] = (need - set(op.columns)) | op.expression.fields() | {"value"}
        elif op.kind == "gate":
            live[i] = (
                need | op.expression.fields() | ({op.by} if op.by != "all" else set())
            )
        elif op.kind == "rank":
            live[i] = (
                (need - {"rank"})
                | {"value"}
                | ({schemas[i].identity} if schemas[i].identity != "all" else set())
            )
        elif op.kind == "aligned_join":
            name, left_key, right_key, identity, time_field, aliases = join_parts(op)
            right = env[name]
            variant = join_variant(schemas[i].kind, right.kind, op.aggregate)
            imported = {alias: source for alias, source in aliases}
            if variant == "bin":
                live[i] = (need - set(imported)) | {left_key}
                wanted = {right_key, time_field, imported[aliases[0][0]]}
            else:
                live[i] = (need - set(imported)) | {left_key}
                if variant == "attach":
                    live[i].add(time_field)
                wanted = {right_key} | {imported[a] for a in need & set(imported)}
            external[name] = external.get(name, set()) | wanted
        else:
            live[i] = ({op.by} if op.by != "all" else set()) | (
                {"value"} if op.aggregate not in ("count_all", "support_bounds") else set()
            )
        # Hidden contribution identities are always maintained in this IR.
        if schemas[i].identity != "all":
            live[i].add(schemas[i].identity)
    return tuple(frozenset(s) for s in live), external


def boolean_count_cutoff(expressions, name):
    cuts = threshold_cuts(expressions, name)
    return max(F(1), max(cuts) + 1) if cuts else None


@dataclass(frozen=True)
class ObservationProgram:
    outputs: tuple[tuple[str, Expr], ...]
    predicates: tuple[Expr, ...]
    projection: Projection
    source_aggregate: str
    domain_policy: str = "existing"

    def evaluate(self, state, metadata):
        if (
            self.projection.presence
            and self.domain_policy != "scalar"
            and not state[-1]
        ):
            return None
        if any(
            self.projection.evaluate(e, state, metadata) is not True
            for e in self.predicates
        ):
            return None
        result = {
            name: self.projection.evaluate(e, state, metadata)
            for name, e in self.outputs
        }
        return result


@dataclass(frozen=True)
class Analysis:
    live: tuple
    summaries: tuple[tuple[Summary, ...], ...]
    decisions: tuple[dict, ...]
    observer_mode: str = "finite"
    # Per-input live sets (name -> per-prefix frozensets); empty without joins.
    input_live: dict = None
    # Plan-only ablation. The compiler retains the real requirements for
    # certificate auditing while relaxing their admission checks explicitly.
    ignore_completion: bool = False
    boundary_demands: tuple = ()

    def __post_init__(self):
        if self.input_live is None:
            object.__setattr__(self, "input_live", {})


def analyze(query: Query, enabled=True, observer_mode="finite", *, ignore_completion=False):
    from .functional import derive_functional
    from .observation_partition import derive_mean_observer

    if observer_mode not in {"finite", "polynomial", "full_fused"}:
        raise ValueError("Unknown observation analysis: " + observer_mode)

    schemas, _ = infer(query)
    live = demands(query, schemas)
    input_live = input_demands(query, live) if query.inputs else {}
    choices = []
    decisions = []
    for i, op in enumerate(query.ops):
        is_bin = op.kind == "aligned_join" and bool(op.aggregate)
        if not is_bin and op.kind not in ("at", "fold", "reduce", "rank"):
            choices.append(())
            continue
        options = [Summary(i, i + 1)]
        if not enabled or op.kind == "rank":
            choices.append(tuple(options))
            continue
        # Bins retain their left payload to identify maximal intervals while
        # their event contributions combine by adjacency. That payload also
        # supplies metadata to the same observation program used by at/fold.
        # Do not reinterpret an ambient field as an internal moment symbol.
        if is_bin and schemas[i].fields & {"s", "q", "n", "rows", "lo", "hi"}:
            choices.append(tuple(options))
            decisions.append({"position": i, "result": "full", "reason": "Bin payload overlaps reserved moment names"})
            continue
        contract = AGGREGATES[op.aggregate].contract
        scalar_domain = not is_bin and op.by == "all"
        domain_policy = "scalar" if scalar_domain else "existing"
        preserve_presence = not is_bin and op.by != "all" and op.domain != "observed"
        env = {name: field(name) for name in schemas[i + 1].fields}
        if op.kind == "at":
            try:
                functional = derive_functional(query, i, schemas, decoder)
                if functional:
                    functional_end, program = functional
                    options.append(
                        Summary(i, functional_end, "functional", functional=program)
                    )
                    decisions.append(
                        {
                            "position": i,
                            "through": functional_end,
                            "result": "functional",
                            "coefficients": repr(program.coefficients),
                            "constant": str(program.constant),
                            "definedness": program.defined,
                            "presence": program.presence,
                            "support_geometry": program.support,
                            "law": "integral linearity + support union/any + producer domain",
                        }
                    )
            except UnsupportedSymbolic as error:
                decisions.append(
                    {
                        "position": i,
                        "result": "functional_unproved",
                        "reason": str(error),
                    }
                )
        decoded = decoder(op.aggregate)
        if is_bin:
            env[op.assignments[0][0]] = decoded["value"]
        else:
            env.update(decoded)
        predicates = []
        end = i + 1
        if op.domain == "observed" and not scalar_domain:
            mass = field(contract.observed_mass)
            predicates.append(expr("known", expr("div", mass, mass)))
        while end < len(query.ops) and query.ops[end].kind in POINTWISE:
            following = query.ops[end]
            if following.kind == "map":
                env["value"] = substitute(following.expression, env)
            elif following.kind == "extend":
                assigned = {
                    name: substitute(e, env) for name, e in following.assignments
                }
                env.update(assigned)
            elif following.kind == "select":
                predicates.append(substitute(following.expression, env))
            elif following.kind == "project":
                env = {k: v for k, v in env.items() if k in following.columns}
            end += 1
        output_names = tuple(sorted(live[end]))
        raw = tuple(env[n] for n in output_names) + tuple(predicates)
        if op.aggregate in {"mean", "stats"} and observer_mode in {
            "finite",
            "full_fused",
        }:
            try:
                program = derive_mean_observer(
                    tuple((n, env[n]) for n in output_names),
                    tuple(predicates),
                    presence=preserve_presence,
                    domain_policy=domain_policy,
                    source_aggregate=op.aggregate,
                )
                if observer_mode == "full_fused":
                    program = replace(
                        program,
                        encoding="moments",
                        projection=replace(
                            program.projection,
                            basis=((F(1), F(0)), (F(0), F(1))),
                            supports=(),
                        ),
                    )
                options.append(Summary(i, end, "observation", observation=program))
                decisions.append(
                    {
                        "position": i,
                        "through": end,
                        "result": "finite_observer",
                        "live_outputs": list(output_names),
                        "effective_boundaries": tuple(str(x) for x in program.cuts),
                        "basis": repr(program.projection.basis),
                        "support": program.projection.supports,
                        "presence": program.projection.presence,
                        "law": "finite mean observation partition + contextual additive quotient",
                    }
                )
                choices.append(tuple(options))
                continue
            except UnsupportedSymbolic as error:
                decisions.append(
                    {
                        "position": i,
                        "through": end,
                        "result": "finite_observer_fallback",
                        "reason": str(error),
                    }
                )
        try:
            normalized, projection = derive(raw)
            source_type = schemas[i].value_type
            if is_bin:
                source_type = input_schemas(query)[op.columns[0]].types[op.assignments[0][1].args[0]]
            if op.aggregate in ("count", "count_all") or (
                op.aggregate == "sum" and source_type == "bool"
            ):
                name = {"count": "n", "count_all": "rows", "sum": "s"}[op.aggregate]
                cutoff = boolean_count_cutoff(normalized, name)
                if (
                    cutoff is not None
                    and len(projection.basis) == 1
                    and projection.basis[0]
                    == tuple(F(v == name) for v in projection.names)
                ):
                    projection = replace(projection, cap=cutoff)
            if observer_mode == "full_fused":
                # Retain the producer's numeric moments, rather than every
                # symbol in the polynomial engine's global coordinate space.
                # Stats additionally exposes extrema/weight: only live stats
                # components belong to this continuation's full-state control.
                numeric = set(AGGREGATES[op.aggregate].fields) & set(projection.names)
                if op.aggregate == "stats":
                    numeric = {name for row in projection.basis
                               for name, coefficient in zip(projection.names,row) if coefficient}
                    numeric.update(projection.supports)
                projection = replace(
                    projection,
                    basis=tuple(
                        tuple(F(a == b) for b in projection.names)
                        for a in projection.names
                        if a in numeric
                    ),
                    cap=None,
                    atom_cuts=(),
                    supports=tuple(
                        n for n in projection.supports if n not in numeric
                    ),
                )
            # Presence is unnecessary if every zero-mass state is discarded.
            # This follows from the pulled-back observation, including a later
            # Project, rather than from a query-name special case.
            if is_bin or scalar_domain or op.domain == "observed":
                projection = replace(projection, presence=False)
            elif op.aggregate in ("count", "count_all"):
                mass_name = "n" if op.aggregate == "count" else "rows"
                for e in predicates:
                    if e.fields() <= {mass_name}:
                        try:
                            if e.eval({mass_name: F(0)}) is not True:
                                projection = replace(projection, presence=False)
                                break
                        except (KeyError, ValueError):
                            pass
            program = ObservationProgram(
                tuple(zip(output_names, normalized[: len(output_names)])),
                normalized[len(output_names) :],
                projection,
                op.aggregate,
                domain_policy,
            )
            summary = Summary(i, end, "observation", observation=program)
            options.append(summary)
            decisions.append(
                {
                    "position": i,
                    "through": end,
                    "live_outputs": list(output_names),
                    "observations": repr(raw),
                    "normalized": repr(normalized),
                    "basis": repr(projection.basis),
                    "atoms": projection.atoms,
                    "ordered_atom_cuts": repr(projection.atom_cuts),
                    "support": projection.supports,
                    "cap": str(projection.cap),
                    "result": "derived",
                    "law": "polynomial factorization + additive projection + registered support/aggregate laws",
                }
            )
        except (UnsupportedSymbolic, ValueError) as error:
            decisions.append(
                {
                    "position": i,
                    "through": end,
                    "result": "full_state",
                    "reason": str(error),
                }
            )
        choices.append(tuple(options))
    boundary = tuple({"position": i, "kind": "left_limit", "fields": op.fields,
                      "keys": "boundary_changed_keys", "values_per_key": len(op.fields),
                      "reader": "previous_tile_last_row", "carry_in_is_sufficient": False}
                     for i, op in enumerate(query.ops) if op.kind == "transition")
    return Analysis(live, tuple(choices), tuple(decisions), observer_mode, input_live,
                    ignore_completion=ignore_completion, boundary_demands=boundary)
