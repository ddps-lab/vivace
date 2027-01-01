"""Intern immutable Summary definitions in shallow stage-node descriptions."""
from dataclasses import fields,is_dataclass,replace
from hashlib import sha256
import json
from .algebra import Summary,NotAdmitted
from .planner import Plan,Interface,Action
from .serde import encode,decode


def digest(value):
    return sha256(json.dumps(value,sort_keys=True,separators=(',',':')).encode()).hexdigest()


def encode_node(node,definitions,identities):
    def visit(value):
        if isinstance(value,Summary):
            if value not in identities:
                body=encode(value);key=digest(body);identities[value]=key;definitions[key]=body
            return {'$summary_ref':identities[value]}
        if isinstance(value,(Plan,Interface,Action)):
            return {'$type':type(value).__name__,**{f.name:visit(getattr(value,f.name)) for f in fields(value)}}
        if isinstance(value,tuple):return {'$tuple':[visit(v) for v in value]}
        return encode(value)
    shallow=replace(node,children=tuple(replace(c,children=(),actions=(),sources=()) for c in node.children))
    return visit(shallow)


def decode_node(value,definitions):
    summaries={}
    def expand(value):
        if isinstance(value,list):return [expand(v) for v in value]
        if not isinstance(value,dict):return value
        if '$summary_ref' in value:
            if set(value)!={'$summary_ref'}:raise NotAdmitted('SUMMARY_REFERENCE','Malformed reference')
            key=value['$summary_ref']
            if key not in summaries:
                if key not in definitions or digest(definitions[key])!=key:
                    raise NotAdmitted('SUMMARY_REFERENCE','Missing or altered Summary definition')
                result=decode(definitions[key])
                if not isinstance(result,Summary):raise NotAdmitted('SUMMARY_REFERENCE','Definition is not a Summary')
                summaries[key]=result
            return summaries[key]
        return {k:expand(v) for k,v in value.items()}
    return decode(expand(value))
