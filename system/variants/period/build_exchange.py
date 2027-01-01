"""Build the multi-file join implementation for the yearly layout experiment."""

from __future__ import annotations

import json
import shutil
import sys
from hashlib import sha256
from pathlib import Path

HERE = Path(__file__).resolve().parent


def digest(p):
    return sha256(p.read_bytes()).hexdigest()


def identity(package):
    h = sha256()
    for path in sorted((package / "observation_exec").glob("*.py")):
        h.update(path.name.encode() + b"\0" + sha256(path.read_bytes()).digest())
    return "observation_exec-sha256:" + h.hexdigest()


def build(source, target):
    source = Path(source).resolve(strict=True)
    target = Path(target).resolve()
    if target.exists() or target.is_relative_to(source):
        raise ValueError("Use an unused target outside the source directory")
    shutil.copytree(
        source,
        target,
        ignore=shutil.ignore_patterns(".git", "__pycache__", "*.pyc", "period_joins"),
    )

    def change(relative, old, new, count=1):
        path = target / relative
        s = path.read_text()
        if s.count(old) != count:
            raise ValueError((relative, old[:45], s.count(old)))
        path.write_text(s.replace(old, new))

    # The paper's separate period build starts from the original join request
    # enumeration. Restore its 128-way receiver option in the copy only.
    import ast
    path = target/"planner_fast/layouts.py"
    initial = path.read_text()
    funcs = [f for f in ast.parse(initial).body if getattr(f,"name",None)=="join_requests"]
    if len(funcs)!=1:
        raise ValueError("Expected one join request builder")
    measured = (HERE/"join_requests.py.in").read_text().rstrip()
    previous = ast.get_source_segment(initial,funcs[0])
    text = initial.replace(previous,measured).replace('    join_right: tuple = (2, 4, 8, 16, 32, 64)            # key ranges of a range exchange','    join_right: tuple = (2, 4, 8, 16, 32, 64, 128)       # key ranges of a range exchange')
    if sha256(text.encode()).hexdigest()!='92e3f6dc5c21bb0caac3d6051105fa10c657fb4604ed2dd66c4012a54fefbe8f':
        raise ValueError("Unexpected join enumeration before period binding")
    path.write_text(text)

    for rel in ("observation_exec/period_exchange.py", "planner_fast/period_index.py"):
        shutil.copyfile(HERE / "overlay" / rel, target / rel)
    change(
        "observation_exec/native_objects.py",
        "    first = sources[0]\n    common = ('dataset', 'format', 'pk_columns', 'group_column', 'value_column',",
        """    first = sources[0]
    if first.get('period_objects'):
        from .period_exchange import bind,require
        require(len(sources)==len(footers)==1, 'One collection per range contract')
        return bind(first,next(iter(footers.values())),cuts,columns)
    common = ('dataset', 'format', 'pk_columns', 'group_column', 'value_column',""",
    )
    change(
        "observation_exec/key_exchange_async.py",
        "            from .compact_join import read_intervals",
        "            from .period_exchange import read_intervals",
        2,
    )
    change(
        "observation_exec/key_exchange.py",
        "    if options:\n        certificate['physical_options'] = options",
        """    if left_source.get('period_objects') or right_source.get('period_objects'):
        from .period_exchange import require
        spans = lambda side: [(m['source']['start'],m['source']['end']) for m in side.get('period_objects',())]
        require(spans(left_source)==spans(right_source) and 'compact_join' in certificate,
                'Paired periods and an admissible compact-join rule are required')
    if options:
        certificate['physical_options'] = options""",
    )
    change(
        "planner_fast/layouts.py",
        "        joins = [JoinInput(request, None, position)\n                 for position, request in enumerate(join_requests(source, query['query'], rules=rules, lefts=lefts))]\n        colocated = _colocated(query['query'], joins, lambda name, sources, profile, call: source.get('colocated_declared'))",
        """        if source.get('period_range'):
            from .period_index import requests
            joins = [JoinInput(r, None, i) for i,r in enumerate(requests(source, query['query'], rules=rules, lefts=lefts))]
        else:
            joins = [JoinInput(request, None, position)
                     for position, request in enumerate(join_requests(source, query['query'], rules=rules, lefts=lefts))]
            colocated = _colocated(query['query'], joins, lambda name, sources, profile, call: source.get('colocated_declared'))""",
    )
    change(
        "planner_fast/join.py",
        "            gets, waves = terms.byte_rule_profile(source_bytes)\n        else:",
        """            gets, waves = terms.byte_rule_profile(source_bytes)
            if x['request']['left_source'].get('period_objects'):
                from .period_index import io_geometry
                side, manifest = ('left',left.manifest) if role=='producer' else ('right',right.manifest)
                key = ('period_io',side,id(manifest))
                if key not in S.cache:
                    S.cache[key] = (manifest, io_geometry(x['request'],side,manifest))
                gets,waves,read_batches = S.cache[key][1]
        else:""",
    )
    change(
        "planner_fast/join.py",
        "        n = level.count\n        zero = np.zeros(n)\n        if role in ('prepare', 'producer', 'key'):",
        "        read_batches = 1\n        n = level.count\n        zero = np.zeros(n)\n        if role in ('prepare', 'producer', 'key'):",
    )
    change(
        "planner_fast/join.py",
        "read_rounds=np.where(source_bytes > 0, 2., 0.),",
        "read_rounds=np.where(source_bytes > 0, 2. * read_batches, 0.),",
    )
    if (source / "planner_fast/read_ahead.py").is_file():
        change(
            "planner_fast/pipeline.py",
            "                attach(reader, store, join)",
            """                if join['left_source'].get('period_objects'):
                    from .period_index import hints
                    hints(reader,store,join,attach)
                else:
                    attach(reader, store, join)""",
        )
    change(
        "observation_exec/key_exchange.py",
        "        refined = layout(spec.keys, window_cuts(spec, time_parts, microseconds=True), 'TK', len(spec.keys))",
        """        from .period_exchange import time_cuts
        refined = layout(spec.keys, time_cuts(spec, left_source, time_parts), 'TK', len(spec.keys))""",
    )
    change(
        "planner_fast/join.py",
        "        made = planner.layout(spec.keys, tiling.window_cuts(spec, parts, microseconds=True), 'TK', len(spec.keys))",
        """        from vivace.observation_exec.period_exchange import time_cuts
        made = planner.layout(spec.keys, time_cuts(spec, left_source, parts), 'TK', len(spec.keys))""",
    )
    change(
        "planner_fast/join.py",
        "        cuts = np.array([start + (end - start) * i // parts for i in range(parts + 1)], dtype=np.int64)",
        """        from vivace.observation_exec.period_exchange import time_edges
        aligned = time_edges(request['left_source'],parts)
        cuts = np.array(aligned or [start + (end - start) * i // parts for i in range(parts + 1)], dtype=np.int64)""",
    )
    changed = {}
    for folder in ("observation_exec", "planner_fast", "planner_v5"):
        for f in sorted((target / folder).glob("*.py")):
            rel = f.relative_to(target)
            if (source / rel).is_file() and digest(source / rel) == digest(f):
                continue
            compile(f.read_text(), str(rel), "exec")
            changed[str(rel)] = digest(f)
    return {"base": identity(source), "worker": identity(target), "changed": changed}


if __name__ == "__main__":
    print(json.dumps(build(*sys.argv[1:]), indent=2))
