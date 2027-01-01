"""Metadata bounds for native work after an identity witness prefix.

These bounds price CPU only. They never construct a witness, change a plan's
proof, prune a physical source read, or lower its loaded-memory footprint.
"""
from collections import OrderedDict
from functools import lru_cache
from pathlib import Path
from types import SimpleNamespace
from .metadata_bounds import source_statistics, _possible, _numeric

_BOUNDS = OrderedDict()


@lru_cache(maxsize=2048)
def _schema(path,size,modified):
    import pyarrow as pa
    import pyarrow.parquet as pq
    import polars as pl
    schema=pq.ParquetFile(path).schema_arrow
    return pl.from_arrow(pa.Table.from_batches([],schema=schema)).schema


def native_select_supported(source,expression):
    """Use the reader's exact predicate guard, with only its footer schema.

    A compound arithmetic expression can require the full-row fallback.
    Scalar comparisons include cuts between two representable values.
    Unknown schemas retain the full CPU basis. No rows are inspected.
    """
    if source is None:return False
    path=Path(source.get('local_path',''))
    if not path.is_file():return False
    from .native_predicate import predicate
    from .fast import Unavailable
    stat=path.stat()
    try:
        predicate(expression,SimpleNamespace(schema=_schema(str(path.resolve()),stat.st_size,stat.st_mtime_ns)),source)
    except (Unavailable,KeyError,TypeError,ValueError):
        return False
    return True


def witness_input_rows(compilation,node,profile,at):
    query=compilation.query
    gate=query.ops[at]
    if (gate.kind!='gate' or gate.by!='key' or len(node.sources)!=1
            or any(op.kind not in ('select','project','gate') for op in query.ops[:at])
            or gate.expression.fields()-{'value'}):
        return None
    sources=profile.get('native_source_descriptors',{})
    if node.sources[0] not in sources:return None
    # Retain the immutable inputs alongside the cached result, preventing id
    # reuse. Keep caches outside the public, JSON-serializable explain profile.
    statistics=profile.get('physical_statistics')
    key=(gate.expression,id(sources),id(statistics),
         profile.get('physical_statistics_sha256'))
    if key not in _BOUNDS:
        entries={}
        bound=None
        for name,source in sources.items():
            stats=source_statistics(source,profile)
            envelope=(stats or {}).get('key_value_rows')
            if (not envelope or envelope.get('schema')!=1
                    or envelope.get('object_sha256')!=source['sha256']
                    or envelope.get('admission_dataset')!=source.get('dataset')
                    or envelope.get('pk_columns')!=source.get('pk_columns')
                    or envelope.get('value_column')!=source.get('value_column')):
                break
            entries[name]=envelope['keys']
        else:
            allowed=set()
            for rows in entries.values():
                for identity,lo,hi,_ in rows:
                    if True in _possible(gate.expression,'value',
                            _numeric(lo) if lo is not None else None,
                            _numeric(hi) if hi is not None else None):
                        allowed.add(identity)
            bound={name:sum(n for identity,_,_,n in rows if identity in allowed)
                        for name,rows in entries.items()}
        _BOUNDS[key]=(sources,statistics,bound)
        if len(_BOUNDS)>64:_BOUNDS.popitem(last=False)
    _BOUNDS.move_to_end(key)
    return (_BOUNDS[key][2] or {}).get(node.sources[0])
