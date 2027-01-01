"""Declarative temporal query syntax, independent of physical plans and query IDs."""

from fractions import Fraction

from .algebra import Expr, Op, Transition, Query, Input, NotAdmitted, infer, field, lit, ARITIES, join_parts

RELATIONAL = {
    "transition": ("transition", {"fields", "time", "prefix"}),
    "select": ("select", {"predicate"}),
    "calculate": ("map", {"expression"}),
    "extend": ("extend", {"fields"}),
    "project": ("project", {"fields"}),
    "snapshot_aggregate": ("at", {"aggregate", "by", "domain"}),
    "period_aggregate": ("fold", {"aggregate", "by", "domain"}),
    "aggregate_results": ("reduce", {"aggregate", "by", "domain"}),
    "fixed_lookup": ("lookup", {"reference", "as"}),
    "period_gate": ("gate", {"by", "predicate"}),
    "rank": ("rank", {"k", "descending"}),
    "aligned_join": (
        "aligned_join",
        {"input", "on", "identity", "time", "aggregate", "fields", "domain"},
    ),
}

INPUT_KINDS = {"timeline": "timeline", "events": "value"}


def scalar(value):
    if not isinstance(value, dict):
        raise NotAdmitted("SOURCE_SCALAR", "Use a field, literal, or scalar operation")
    if set(value) == {"field"} and isinstance(value["field"], str):
        return field(value["field"])
    if set(value) == {"literal"}:
        v = value["literal"]
        if isinstance(v, dict) and set(v) == {"numerator", "denominator"}:
            a, b = v["numerator"], v["denominator"]
            if not all(type(x) is int for x in (a, b)) or not b:
                raise NotAdmitted(
                    "SOURCE_LITERAL",
                    "Rational literal requires integers and nonzero denominator",
                )
            return lit(Fraction(a, b))
        if v is None or isinstance(v, (bool, str, int, float)):
            try:
                return lit(v)
            except (ValueError, OverflowError) as error:
                raise NotAdmitted(
                    "SOURCE_LITERAL", "Use finite rational numeric literals"
                ) from error
        raise NotAdmitted("SOURCE_LITERAL", "Unsupported literal")
    if set(value) == {"op", "args"} and value["op"] in ARITIES:
        args = value["args"]
        if isinstance(args, list) and len(args) == ARITIES[value["op"]]:
            return Expr(value["op"], tuple(scalar(a) for a in args))
    raise NotAdmitted("SOURCE_SCALAR", "Unknown scalar operation or arity")


def translate_steps(steps, current_identity="key"):
    if not isinstance(steps, list):
        raise NotAdmitted("SOURCE_SYNTAX", "Declare an ordered step list")
    operations = []
    for step in steps:
        if not isinstance(step, dict) or step.get("op") not in RELATIONAL:
            raise NotAdmitted("SOURCE_OPERATOR", "Unsupported relational operation")
        name, allowed = RELATIONAL[step["op"]]
        if set(step) - allowed - {"op"}:
            raise NotAdmitted("SOURCE_OPERATOR", "Unknown fields on " + step["op"])
        try:
            if name in {"at", "fold", "reduce"}:
                operation = Op(
                    name,
                    step["aggregate"],
                    step.get("by", "all"),
                    domain=step.get("domain", "existing"),
                )
            elif name in {"map", "select", "gate"}:
                key = "expression" if name == "map" else "predicate"
                operation = Op(
                    name,
                    by=step.get("by", "key" if name == "gate" else "all"),
                    expression=scalar(step[key]),
                )
            elif name == "transition":
                if not isinstance(step["fields"], list):
                    raise NotAdmitted("TRANSITION_FIELDS", "Fields must be an explicit list")
                operation = Transition(fields=tuple(step["fields"]),
                                       time=step.get("time", "time"), prefix=step.get("prefix", "prev_"))
            elif name == "lookup":
                operation = Op(
                    name, expression=scalar(step["reference"]), columns=(step["as"],)
                )
            elif name == "rank":
                operation = Op(
                    name, k=step["k"], descending=step.get("descending", True)
                )
            elif name == "extend":
                if not isinstance(step["fields"], dict):
                    raise NotAdmitted("SOURCE_ALIAS", "Extend fields must be a mapping")
                operation = Op(
                    name,
                    assignments=tuple(
                        (n, scalar(e)) for n, e in step["fields"].items()
                    ),
                )
            elif name == "aligned_join":
                on = step.get("on", "key")
                if isinstance(on, str):
                    on = [on, on]
                if (
                    not isinstance(on, list)
                    or len(on) != 2
                    or not all(isinstance(x, str) for x in on)
                    or not isinstance(step["input"], str)
                ):
                    raise NotAdmitted(
                        "SOURCE_JOIN", "Join declares an input and one key field per side"
                    )
                imports = step.get("fields", {})
                if not isinstance(imports, dict) or not all(
                    isinstance(k, str) and isinstance(v, str) for k, v in imports.items()
                ):
                    raise NotAdmitted("SOURCE_JOIN", "Join fields map aliases to input fields")
                identity = step.get("identity", current_identity)
                columns = (step["input"], on[0], on[1], identity)
                if step.get("time") is not None:
                    columns += (step["time"],)
                operation = Op(
                    name,
                    aggregate=step.get("aggregate", ""),
                    columns=columns,
                    assignments=tuple((alias, field(source)) for alias, source in imports.items()),
                    domain=step.get("domain", "existing"),
                )
                current_identity = identity
            else:
                if not isinstance(step["fields"], list):
                    raise NotAdmitted(
                        "SOURCE_PROJECTION", "Project fields must be a list"
                    )
                operation = Op(name, columns=tuple(step["fields"]))
        except KeyError as error:
            raise NotAdmitted(
                "SOURCE_OPERATOR", "Missing required field: " + str(error)
            ) from error
        operations.append(operation)
    return tuple(operations)


def translate_inputs(inputs):
    if not isinstance(inputs, dict):
        raise NotAdmitted("SOURCE_SYNTAX", "Inputs map names to declarations")
    result = []
    for name, declaration in inputs.items():
        if not isinstance(name, str) or not isinstance(declaration, dict):
            raise NotAdmitted("SOURCE_SYNTAX", "Each input is a named mapping")
        if set(declaration) - {"kind", "input_types", "time", "source", "steps"}:
            raise NotAdmitted("SOURCE_SYNTAX", "Unknown input declaration fields")
        if "source" in declaration:
            if {"kind", "input_types", "time"} & set(declaration):
                raise NotAdmitted(
                    "SOURCE_SYNTAX", "A derived input declares only source and steps"
                )
            result.append(
                Input(
                    name,
                    source=declaration["source"],
                    ops=translate_steps(declaration.get("steps", [])),
                )
            )
            continue
        kind = declaration.get("kind", "timeline")
        if kind not in INPUT_KINDS:
            raise NotAdmitted("SOURCE_SYNTAX", "Input kind is timeline or events")
        types = declaration.get("input_types", {})
        if not isinstance(types, dict):
            raise NotAdmitted("SOURCE_SCHEMA", "Input types must map field names to types")
        result.append(
            Input(
                name,
                kind=INPUT_KINDS[kind],
                input_types=tuple(types.items()),
                time=declaration.get("time", ""),
            )
        )
    return tuple(result)


def translate(document):
    """Translate the declared language and check temporal/scalar/domain types."""
    if isinstance(document, dict) and document.get("source") == "rows":
        from .relational import RelationalQuery

        return RelationalQuery.from_document(document)
    if not isinstance(document, dict) or set(document) - {
        "source",
        "steps",
        "input_types",
        "label",
        "inputs",
    }:
        raise NotAdmitted("SOURCE_SYNTAX", "Unknown query document fields")
    if document.get("source") != "history" or not isinstance(
        document.get("steps"), list
    ):
        raise NotAdmitted("SOURCE_SYNTAX", "Declare history and an ordered step list")
    input_types = document.get("input_types", {})
    if not isinstance(input_types, dict):
        raise NotAdmitted("SOURCE_SCHEMA", "Input types must map field names to types")
    query = Query(
        translate_steps(document["steps"]),
        label=document.get("label", ""),
        input_types=tuple(input_types.items()),
        inputs=translate_inputs(document.get("inputs", {})),
    )
    infer(query)
    return query


def scalar_document(expression):
    if expression.op == "field":
        return {"field": expression.args[0]}
    if expression.op == "lit":
        value = expression.args[0]
        return {
            "literal": {"numerator": value.numerator, "denominator": value.denominator}
            if isinstance(value, Fraction)
            else value
        }
    return {"op": expression.op, "args": [scalar_document(a) for a in expression.args]}


def step_documents(ops):
    reverse = {v[0]: k for k, v in RELATIONAL.items()}
    steps = []
    for op in ops:
        if op.kind not in reverse:
            raise NotAdmitted("SOURCE_OPERATOR", "No source syntax for " + op.kind)
        step = {"op": reverse[op.kind]}
        if op.kind in {"at", "fold", "reduce"}:
            step.update(aggregate=op.aggregate, by=op.by, domain=op.domain)
        elif op.kind in {"map", "select", "gate"}:
            step["expression" if op.kind == "map" else "predicate"] = scalar_document(
                op.expression
            )
            if op.kind == "gate":
                step["by"] = op.by
        elif op.kind == "transition":
            step.update(fields=list(op.fields), time=op.time, prefix=op.prefix)
        elif op.kind == "lookup":
            step.update(
                reference=scalar_document(op.expression), **{"as": op.columns[0]}
            )
        elif op.kind == "rank":
            step.update(k=op.k, descending=op.descending)
        elif op.kind == "extend":
            step["fields"] = {n: scalar_document(e) for n, e in op.assignments}
        elif op.kind == "aligned_join":
            name, left_key, right_key, identity, time_field, aliases = join_parts(op)
            step.update(input=name, on=[left_key, right_key], identity=identity)
            if time_field is not None:
                step["time"] = time_field
            if op.aggregate:
                step.update(aggregate=op.aggregate, domain=op.domain)
            step["fields"] = dict(aliases)
        else:
            step["fields"] = list(op.columns)
        steps.append(step)
    return steps


def source_document(query):
    """Export supported IR as reviewable source syntax, preserving exact literals."""
    from .relational import RelationalQuery

    if isinstance(query, RelationalQuery):
        return query.document()
    document = {
        "source": "history",
        "label": query.label,
        "input_types": dict(query.input_types),
        "steps": step_documents(query.ops),
    }
    if query.inputs:
        kinds = {v: k for k, v in INPUT_KINDS.items()}
        inputs = {}
        for inp in query.inputs:
            if inp.source:
                inputs[inp.name] = {"source": inp.source, "steps": step_documents(inp.ops)}
            else:
                inputs[inp.name] = {"kind": kinds[inp.kind], "input_types": dict(inp.input_types)}
                if inp.time:
                    inputs[inp.name]["time"] = inp.time
        document["inputs"] = inputs
    return document
