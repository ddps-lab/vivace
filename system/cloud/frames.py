"""Vivace worker frames. Only installed packages and the public source enter the ZIP.
Lambda supplies the standard library and constructs dataclasses at import.
"""

import ast
import hashlib
import marshal
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import zstandard as z

HERE = Path(__file__).resolve().parent
PAGE = 4096
HOT_FRAME = 768
COPY_FRAME = 1 << 20
TASK = "/var/task/"
# pyarrow.compute makes 279 wrappers with documentation when it is imported; here a wrapper is made when it is first used
ON_DEMAND = '''def __getattr__(name):
    """The wrapper of a compute function, made when it is first used."""
    cpp = {'and_': 'and', 'or_': 'or', 'utf8_zfill': 'utf8_zero_fill'}.get(name, name)
    try: func = function_registry().get_function(cpp)
    except KeyError: raise AttributeError(f"module 'pyarrow.compute' has no attribute {name!r}") from None
    if func.kind == 'hash_aggregate' or func.kind == 'scalar_aggregate' and func.arity == 0: raise AttributeError(f"module 'pyarrow.compute' has no attribute {name!r}")
    wrapper = globals()[name] = _wrap_function({'and': 'and_', 'or': 'or_'}.get(cpp, cpp), func)
    return wrapper


def _decorate_compute_function(wrapper, exposed_name, func, options_class):
    doc = func._doc
    wrapper.__arrow_compute_function__ = dict(name=func.name, arity=func.arity, options_class=doc.options_class, options_required=doc.options_required)
    wrapper.__name__ = wrapper.__qualname__ = exposed_name
    return wrapper
'''
EDITS = {
    "pyarrow.compute": [
        (
            '_make_global_functions()\n# Alias for consistency; globals() is needed to avoid Python lint errors\nutf8_zfill = utf8_zero_fill = globals()["utf8_zero_fill"]\n',
            ON_DEMAND,
        ),
        ("from pyarrow import _compute_docstrings\n", ""),
        ("from pyarrow.vendored import docscrape\n", ""),
    ]
}


class Strip(ast.NodeTransformer):
    """Leaves docstrings out. A body that is only a docstring keeps an empty one: Polars recognizes such methods and gives them an implementation."""

    def body(self, node):
        self.generic_visit(node)
        b = node.body
        if (
            b
            and isinstance(b[0], ast.Expr)
            and isinstance(b[0].value, ast.Constant)
            and isinstance(b[0].value.value, str)
        ):
            if len(b) > 1 or isinstance(node, ast.Module):
                node.body = b[1:]
            else:
                b[0].value.value = ""
        return node

    visit_FunctionDef = visit_AsyncFunctionDef = visit_ClassDef = visit_Module = body


def packed(data, level):
    return z.ZstdCompressor(level=level, write_checksum=True).compress(bytes(data))


def modules(roots):
    """name -> (is package, path in the function, marshalled code)"""
    out = {}
    for root, skip in roots:
        for path in sorted(root.rglob("*.py")):
            rel = path.relative_to(root).as_posix()
            parts = rel[:-3].split("/")
            if "__pycache__" in parts or not all(p.isidentifier() for p in parts):
                continue
            package = parts[-1] == "__init__"
            name = ".".join(parts[:-1] if package else parts)
            if name.split(".")[0] in skip:
                continue
            source = path.read_text(encoding="utf8")
            for old, new in EDITS.get(name, ()):
                if source.count(old) != 1:
                    raise ValueError(name)
                source = source.replace(old, new)
            out[name] = (
                int(package),
                TASK + rel,
                marshal.dumps(
                    compile(
                        Strip().visit(ast.parse(source)), TASK + rel, "exec", dont_inherit=True, optimize=0
                    )
                ),
            )
    return out


def code_bundle(roots, record, early):
    """(code.bin, code.idx). The two initial frames follow the recorded import order."""
    mods = modules(roots)
    first = [m for m in record["order"] if m in mods]
    one = [m for m in first if m in set(early)]
    two = [m for m in first if m not in set(early)]
    blob = bytearray()
    frames = []
    index = {}

    def frame(names, more=()):
        b = bytearray()
        at = {}
        for n, x in [(n, mods[n][2]) for n in names] + list(more):
            at[n] = (len(b), len(x))
            b += x
        c = packed(b, 19)
        frames.append((len(blob), len(c), len(b)))
        blob.extend(c)
        return at

    at = frame(one, [("", marshal.dumps({}))])
    texts = at.pop("")
    for n in one:
        index[n] = (0, *at[n], *mods[n][:2])
    at = frame(two)
    for n in two:
        index[n] = (1, *at[n], *mods[n][:2])
    for n in sorted(set(mods) - set(first)):
        a = frame([n])
        index[n] = (len(frames) - 1, *a[n], *mods[n][:2])
    print(
        f"code: {len(one)} modules before the libraries, {len(two)} after, {len(index) - len(first)} on demand, {len(blob) / 1e6:.1f} MB"
    )
    return bytes(blob), marshal.dumps(
        dict(python="runtime standard library", frames=frames, modules=index, texts=texts, early=one)
    )


def library_bundle(folder, layout):
    """Index the actual libraries. A changed file layout uses whole-file loading."""
    files = [dict(record) for record in layout["files"]]
    names = [f["name"] for f in files]
    data = {name: (folder / name).read_bytes() for name in names}
    whole = any(len(data[f["name"]]) != f["size"] for f in files)
    if whole:
        print("Native file sizes changed. Workers will load complete libraries from S3.")
    copy = bytearray()
    for f in files:
        raw = data[f["name"]]
        if not raw:
            raise ValueError(f"Empty native library: {f['name']}")
        f["size"] = len(raw)
        if whole:
            f["pages"], f["once"] = [], []
        f["frames"] = []
        parts = [raw[a : a + COPY_FRAME] for a in range(0, len(raw), COPY_FRAME)]
        with ThreadPoolExecutor(4) as pool:
            for k, c in enumerate(pool.map(lambda x: packed(x, 12), parts)):
                f["frames"].append(
                    (len(copy), len(c), k * COPY_FRAME, len(parts[k]), hashlib.sha256(c).hexdigest())
                )
                copy.extend(c)
    hot = bytearray()
    frames = []
    if not whole:
        for page_ranges in layout["frames"]:
            put(hot, frames, page_ranges, names, data)
    index = marshal.dumps(dict(files=files, hot=frames, arrow=layout["arrow"], size=len(copy), whole=whole))
    return bytes(hot), index, bytes(copy)


def put(hot, frames, current, names, data):
    raw = b"".join(data[names[i]][a * PAGE : (a + c) * PAGE] for i, a, c in current)
    c = packed(raw, 9)
    frames.append([len(hot), len(c), len(raw), hashlib.sha256(c).hexdigest(), [list(r) for r in current]])
    hot += c
