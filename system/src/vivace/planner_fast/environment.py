"""The process environment of the planner: where the engine comes from and where referenced files are.

This is the one place that differs between deployments of the planner.

* The engine.  `preload` imports the Vivace modules used to generate plans, read
  file metadata and construct the selected execution graph before a query arrives.
* Referenced files.  Source records name metadata files (storage descriptors, range
  manifests, statistics documents) by path and SHA-256, and data files by path.  Where a
  record's path is not the file's place on this machine, `install(locations)` makes the
  engine read the file from the place recorded at registration.  The records are not
  changed.  With every path valid as recorded the map is empty and nothing is replaced.

A query whose facts are all in the catalog reads none of these files; the engine opens
them when the catalog lacks a per-file probe, and for join plans (storage descriptors and
footers of the two originals).
"""
import os
import sys
from functools import lru_cache
from hashlib import sha256

from .engine import preload as _preload_engine

# engine modules imported while a selected plan is turned into engine objects and a recipe
_LATE = ('observation_exec.graph_transport', 'observation_exec.row_group_binding', 'observation_exec.partial_columnar',
         'observation_exec.read_bundle', 'observation_exec.ready_merge', 'observation_exec.transitions',
         'observation_exec.stream_partials', 'observation_exec.transition_readers', 'observation_exec.native_dependencies',
         'observation_exec.native_identity', 'observation_exec.native_predicate', 'observation_exec.coalesce')


def preload():
    """Import the planner's engine modules (process start)."""
    import importlib
    _preload_engine()
    for name in _LATE:
        importlib.import_module('vivace.' + name)
    import numpy.ma  # noqa: F401 - numpy imports it on the first np.unique
    # the engine imports the Parquet reader inside the functions that read a footer or a statistics
    # document; the planner's own last step is a module of its own
    import pyarrow.parquet  # noqa: F401
    from . import materialize  # noqa: F401


class Locations:
    """Recorded reference -> the file's place on this machine."""

    def __init__(self, locations=None):
        locations = locations or {}
        self.by_sha = dict(locations.get('by_sha') or {})
        self.by_path = dict(locations.get('by_path') or {})
        # object digest -> a file that holds the object's footer, for a record without a local path
        self.by_object = dict(locations.get('by_object') or {})

    def metadata(self, reference):
        """The path of a {path, sha256} reference."""
        found = self.by_sha.get(reference.get('sha256')) or self.by_path.get(reference.get('path'))
        return found or reference['path']

    def path(self, text):
        return self.by_path.get(str(text), text)

    def data(self, source):
        text = source.get('local_path')
        if text:
            return self.by_path.get(text, text)
        return self.by_object.get(source.get('sha256'))

    def document(self):
        return dict(by_sha=dict(self.by_sha), by_path=dict(self.by_path), by_object=dict(self.by_object))


_INSTALLED = []


def install(locations):
    """Make the engine read referenced metadata and data files from their recorded places.

    Wraps the engine functions that open a reference: the metadata reference reader, the
    footer accounting of a source, the footer groups of the state bounds, the width
    contract of a storage descriptor (with its registry of descriptors; read once per
    object, descriptor and file state: `located_widths`), the request geometry
    of a footer, and the two functions that read an object's schema from its file (column
    widths, the native predicate guard).  Returns the `Locations` in use.  Calling it again
    replaces the map.
    """
    where = locations if isinstance(locations, Locations) else Locations(locations)
    if _INSTALLED:
        _INSTALLED[0].by_sha, _INSTALLED[0].by_path = where.by_sha, where.by_path
        _INSTALLED[0].by_object = where.by_object
        return _INSTALLED[0]
    _INSTALLED.append(where)
    where = _INSTALLED[0]
    import importlib
    name = lambda module: importlib.import_module('vivace.' + module)
    storage_pricing, axis_statistics = name('observation_exec.storage_pricing'), name('observation_exec.axis_statistics')
    source_memory, structural_memory = name('observation_exec.source_memory'), name('observation_exec.structural_memory')
    storage_descriptors = name('observation_exec.storage_descriptors')
    state_bounds, v5 = name('planner_v5.state_bounds'), name('planner_v5.model')
    reference = storage_pricing._reference
    footer_groups, widths = state_bounds._footer_groups, structural_memory._storage_width_contract
    request_profile, footer_profile = storage_pricing.range_request_profile, v5._footer_request_profile
    read_descriptor = storage_descriptors._read
    kernel_cardinality = name('observation_exec.kernel_cardinality')
    select_supported, schema_widths = kernel_cardinality.native_select_supported, source_memory.schema_widths

    def local(item):
        if not isinstance(item, dict):
            return item
        if not item.get('local_path'):
            # a record without a local path: the metadata functions read the footer container of the object
            found = where.by_object.get(item.get('sha256'))
            return {**item, 'local_path': found} if found else item
        found = where.data(item)
        return item if found == item['local_path'] else {**item, 'local_path': found}

    def described(item):
        item = local(item)
        ref = item.get('storage_descriptor') if isinstance(item, dict) else None
        if isinstance(ref, dict) and ref.get('path') and ref.get('sha256'):
            found = where.metadata(ref)
            if found != ref['path']:
                item = {**item, 'storage_descriptor': {**ref, 'path': found}}
        return item

    registries = {}

    def located_registry(registry):
        """A width registry (object digest -> descriptor reference) with every reference at its place here."""
        if not registry:
            return registry
        found = registries.get(id(registry))
        if found is None or found[0] is not registry:
            located = {key: ({**ref, 'path': where.metadata(ref)} if isinstance(ref, dict) and ref.get('path') and ref.get('sha256') else ref)
                       for key, ref in registry.items()}
            found = registries[id(registry)] = (registry, located)
            if len(registries) > 64:
                registries.pop(next(iter(registries)))
        return found[1]

    contracts, documents = {}, {}

    def stamp(path):
        """(path, size, modification time) of a file a width contract is read from, or None."""
        try:
            found = os.stat(path)
        except (OSError, TypeError, ValueError):
            return None
        return str(path), found.st_size, found.st_mtime_ns

    def reference_key(ref):
        if ref is None:
            return None
        if isinstance(ref, (str, os.PathLike)):
            return stamp(ref)
        if isinstance(ref, dict) and isinstance(ref.get('path'), str) and ref.get('sha256'):
            return ref['sha256'], stamp(ref['path'])
        return False                    # a descriptor given in place: read every time

    def located_widths(obj, registry=None):
        """The width contract of an object, read once per object, descriptor reference and file state.

        The engine reads the descriptor document and the object's footer on every call; a join selection asks
        for the contract of the same two or three objects for every plan it derives.  The contract is a function
        of the object record (digest, size, footer file) and of the descriptor it is read from, so it is kept
        under those, with the size and modification time of both files: a file that changes is read again.  A
        call that raises keeps nothing.
        """
        item, located = described(obj), located_registry(registry)
        if not isinstance(item, dict):
            return widths(item, located)
        primary, registered = reference_key(item.get('storage_descriptor')), reference_key((located or {}).get(item.get('sha256')))
        if primary is False or registered is False:
            return widths(item, located)
        key = (item.get('sha256'), item.get('bytes'), stamp(item.get('local_path')) if item.get('local_path') else None, primary, registered)
        if key in contracts:
            return contracts[key]
        contract = widths(item, located)
        if len(contracts) >= 512:
            contracts.pop(next(iter(contracts)))
        contracts[key] = contract
        return contract

    def located_reference(ref):
        if isinstance(ref, dict) and isinstance(ref.get('path'), str) and ref.get('sha256'):
            found = where.metadata(ref)
            if found != ref['path']:
                ref = {**ref, 'path': found}
        return reference(ref)

    def located_structural(source, **options):
        if options.get('object_descriptor') is not None:
            options['object_descriptor'] = local(options['object_descriptor'])
        # without the engine's cache, whose key is the JSON text of the record and of its row-group index: the planner
        # asks once per object, projection and stage, and keeps the answer itself (model_struct)
        return source_memory._structural_input(local(source), **options)

    storage_pricing._reference = axis_statistics._reference = located_reference
    source_memory.structural_input = structural_memory.structural_input = located_structural
    state_bounds._footer_groups = lambda source: footer_groups(described(source))
    structural_memory._storage_width_contract = located_widths
    # the two engine functions that read an object's schema from its local file: they get the located record,
    # so they read the footer the settings name (a footer container) and not a data file that happens to be here
    kernel_cardinality.native_select_supported = lambda source, expression: select_supported(local(source), expression)
    source_memory.schema_widths = lambda source: schema_widths(local(source))
    storage_pricing.range_request_profile = lambda source, **options: request_profile(local(source), **options)
    v5._footer_request_profile = lambda source, columns: footer_profile(local(source), columns)

    def read_document(path):
        """(bytes, document) of a descriptor file, decoded once for its three readers: the check of a reference, the
        validated descriptor and the width contract.  They read the document only."""
        found = where.path(path)
        key = stamp(found)
        if key is None:
            return read_descriptor(found)
        if key not in documents:
            if len(documents) >= 512:
                documents.pop(next(iter(documents)))
            documents[key] = read_descriptor(found)
        return documents[key]

    @lru_cache(maxsize=2048)
    def read_reference(path, digest, size, modified):
        raw, document = read_document(path)
        if sha256(raw).hexdigest() != digest:
            raise ValueError('Immutable metadata reference digest mismatch')
        return document
    storage_descriptors._read = read_document
    storage_pricing._read_reference = read_reference
    return where


def guard(allowed_write_roots=()):
    """Keep planning offline and away from Parquet data pages; returns the counters.

    Network calls and Parquet body reads raise.  Footer reads are counted.  Writes are
    allowed under `allowed_write_roots` only (the output of a measurement).
    """
    from pathlib import Path
    import pyarrow.parquet as pq
    audit = dict(aws_calls=0, data_page_scans=0, blocked_network_calls=0, blocked_data_page_calls=0, footer_reads=0)

    def forbidden(*args, **kwargs):
        audit['blocked_data_page_calls'] += 1
        raise RuntimeError('Parquet data body access is forbidden while planning')
    for attribute in ('read_table', 'read_pandas'):
        setattr(pq, attribute, forbidden)
    for attribute in ('read', 'read_row_group', 'read_row_groups', 'iter_batches'):
        setattr(pq.ParquetFile, attribute, forbidden)
    try:
        import polars as pl
        for attribute in ('read_parquet', 'scan_parquet'):
            setattr(pl, attribute, forbidden)
    except ImportError:
        pass
    original = pq.read_metadata

    def footer(*args, **kwargs):
        audit['footer_reads'] += 1
        return original(*args, **kwargs)
    pq.read_metadata = footer
    roots = [Path(root).resolve() for root in allowed_write_roots]

    def hook(event, args):
        if event in ('socket.connect', 'socket.connect_ex', 'socket.getaddrinfo', 'socket.sendto', 'socket.bind'):
            audit['blocked_network_calls'] += 1
            raise RuntimeError('Planning is offline: ' + event)
        if event == 'open' and isinstance(args[0], (str, os.PathLike)):
            mode, flags = args[1:3]
            writing = (isinstance(mode, str) and any(x in mode for x in 'wax+')) or (
                isinstance(flags, int) and flags & (os.O_WRONLY | os.O_RDWR | os.O_CREAT | os.O_TRUNC | os.O_APPEND))
            if writing:
                path = Path(args[0]).absolute()
                if str(path) != '/dev/null' and not any(path.is_relative_to(root) for root in roots):
                    raise RuntimeError('Write outside the output directory: ' + str(path))
    sys.addaudithook(hook)
    return audit
