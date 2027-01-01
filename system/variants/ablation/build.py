"""Build the optional Figure 10 variants under a separate source directory."""

import argparse
from pathlib import Path
import shutil
import subprocess

HERE = Path(__file__).resolve().parent


def build(target, compiler="g++"):
    src = HERE.parents[1] / "src" / "vivace"
    target = target.resolve()
    if target.exists() or target.is_relative_to(src):
        raise ValueError("Choose a new directory outside the engine")
    shutil.copytree(
        src,
        target / "vivace",
        ignore=shutil.ignore_patterns("__pycache__", "*.pyc"),
    )
    path = target / "vivace" / "observation_exec"
    for module in ("stage_stream.py", "join_control.py"):
        shutil.copyfile(HERE / module, path / module)

    def switch(file, old, new):
        f = path / file
        s = f.read_text()
        if s.count(old) != 1:
            raise ValueError((file, "Unexpected source version"))
        f.write_text(s.replace(old, new))

    f = "key_exchange.py"
    switch(
        f,
        "time_exchange_objects='partition_objects', known=None):",
        "time_exchange_objects='partition_objects', known=None, measurement=None):",
    )
    switch(
        f,
        "    routes, time_nodes, time_outputs, node_wire = {}, {}, {}, {}",
        "    if measurement is not None:\n        from .join_control import controlled\n        from .compact_join import derive as derive_compact\n        if known is not None or options:\n            raise NotAdmitted('JOIN_CONTROL','controls require their own full derivation with projected intervals')\n        root = controlled(root,measurement,query,time_parts,derive_compact(query,key_comp.analysis,left_source,right_source,affinity))\n        comp = replace(comp,plans=[root])\n        raw['measurement']=measurement\n    routes, time_nodes, time_outputs, node_wire = {}, {}, {}, {}",
    )
    switch(
        f,
        "    if not options:\n        from .compact_join import derive as compact_rule",
        "    if measurement is not None:\n        certificate['measurement']=dict(arm=measurement,plan=root.fingerprint)\n        if measurement=='C':\n            certificate['boundary_state']['rule']='half_open_intersected_rows_v1'\n    if not options:\n        from .compact_join import derive as compact_rule",
    )
    f = "key_exchange_graph.py"
    switch(f, "reader=None, known=None):", "reader=None, known=None, measurement=None):")
    switch(
        f,
        "time_exchange_objects=time_exchange_objects,known=known)",
        "time_exchange_objects=time_exchange_objects,known=known,measurement=measurement)",
    )
    switch(
        f,
        "    if 'compact_join' in certificate:",
        "    if raw.get('measurement') is not None or 'measurement' in certificate:\n        if raw.get('measurement') not in ('C','D','E') or certificate.get('measurement') != dict(arm=raw.get('measurement'),plan=graph['plan_id']):\n            raise NotAdmitted('JOIN_CONTROL','control certificate mismatch')\n    if 'compact_join' in certificate:",
    )
    f = "compact_join.py"
    switch(
        f,
        "        n = witness_identities(left,right).n_unique()",
        "        if node.interface.summary is None:\n            from .join_control import witness_markers\n            return witness_markers(comp,node,rule,left,right,start)\n        n = witness_identities(left,right).n_unique()",
    )
    switch(
        f,
        "    prefix = rule['prefix']\n    suffix = replace(node,",
        "    prefix = rule['prefix']\n    if node.interface.summary is None and node.interface==Interface(prefix):\n        # Fresh identifiers need to stay disjoint across key workers until the time worker runs AT.\n        ident=pl.concat_str([pl.lit(node.node+'/'),pl.col('key').struct.field('key')])\n        table=table.with_columns(ident.alias('key'))\n        desc['fields']['key']=dict(kind='string',column='key')\n        desc['encoding']='intervals'\n        trace=dict(actual_kernel='joined_rows',native_join=dict(rows=pieces.height,method=rule['mode'],position=0))\n        return ColumnarReady(table,desc),dict(native_kernel_trace=trace,native_kernel_seconds=perf_counter()-start,\n                        compact_join_rule=rule['mode'],native_join_columnar=True)\n    suffix = replace(node,",
    )
    f = "time_exchange_transport.py"
    switch(
        f,
        "    if any(op.kind not in POINTWISE for op in ops[:a]):\n        return False",
        "    if any(op.kind not in POINTWISE for op in ops[:a]):\n        from .broadcast_join import filtering_contract\n        from .key_exchange import RangeCoPartition\n        if a!=2 or ops[0].kind!='aligned_join' or ops[1].kind!='select' or not isinstance(compilation.layout.co_partition,RangeCoPartition):\n            return False\n        rule=filtering_contract(compilation.query,compilation.analysis)\n        if rule['completion']!='time' or rule['prefix']!=a or ops[a].by!='all' or ops[a].aggregate!='sum':\n            return False",
    )
    switch(
        "ready_merge.py",
        "    result = try_leaf(\n        compilation, leaf, bundled.table,",
        "    if not bundled.description['temporal']:\n        from .scalar_kernels import continue_scalar\n        return continue_scalar(compilation,leaf,bundled,trace=trace)\n    result = try_leaf(\n        compilation, leaf, bundled.table,",
    )
    switch(
        "ready_merge.py",
        "    bundled = try_merge(compilation, node, store, references, allow_suffix=True)",
        "    if not join_inputs:\n        from .stage_stream import ready\n        out = ready(compilation, node, store, references, trace)\n        if out is not None:\n            return out\n    bundled = try_merge(compilation, node, store, references, allow_suffix=True)",
    )
    subprocess.run(
        [
            compiler,
            "-std=c++17",
            "-O3",
            "-fPIC",
            "-shared",
            str(HERE / "delta.cpp"),
            "-o",
            str(path / "delta.so"),
        ],
        check=True,
    )
    for mod in path.glob("*.py"):
        compile(mod.read_text(), str(mod), "exec")
    return path


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("output", type=Path)
    cli.add_argument("--compiler", default="g++")
    args = cli.parse_args()
    print(build(args.output, args.compiler))
