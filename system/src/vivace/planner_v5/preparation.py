"""Measured local source reads during one-time sidecar preparation.

read_bytes counts bytes returned by file reads, including repeated reads and
page-cache hits. It is not a disk/network traffic measurement. Identity hashing
is charged separately from footer/column statistics; aligned right inputs are
included and identified by path. Timings never enter immutable sidecars.
"""
from collections import defaultdict
from contextlib import contextmanager
from contextvars import ContextVar
import io
from time import perf_counter

_CURRENT = ContextVar('source_preparation', default=None)


class _Reader(io.BufferedReader):
    def __init__(self, path, meter):
        super().__init__(io.FileIO(path, 'rb'))
        self.meter, self.path = meter, str(path)

    def read(self, size=-1):
        data = super().read(size)
        self.meter.reads[(self.path, self.meter.phase)] += len(data)
        return data

    def readinto(self, buffer):
        count = super().readinto(buffer)
        self.meter.reads[(self.path, self.meter.phase)] += count or 0
        return count


class Preparation:
    def __init__(self):
        self.reads = defaultdict(int)
        self.seconds = defaultdict(float)
        self.columns = defaultdict(set)
        self.phase = 'statistics'
        self.handles = []

    @contextmanager
    def stage(self, name):
        previous, self.phase = self.phase, name
        began = perf_counter()
        try:
            yield
        finally:
            self.seconds[name] += perf_counter() - began
            self.phase = previous

    def report(self):
        elapsed = perf_counter() - self.began
        verification = self.seconds['identity_verification']
        kinds = ('identity_verification', 'statistics')
        return dict(elapsed_seconds=elapsed, read_bytes=sum(self.reads.values()),
                    scan_type='column_scan' if self.columns else 'footer_only',
                    read_bytes_scope='bytes returned by measured file reads, including cache hits and rereads; not disk I/O',
                    identity_verification=dict(elapsed_seconds=verification,
                                               read_bytes=sum(n for (_, p), n in self.reads.items() if p == kinds[0])),
                    statistics=dict(elapsed_seconds=elapsed - verification,
                                    read_bytes=sum(n for (_, p), n in self.reads.items() if p == kinds[1])),
                    inputs=[dict(path=path, read_bytes=sum(self.reads[(path, p)] for p in kinds),
                                 identity_read_bytes=self.reads[(path, kinds[0])],
                                 statistics_read_bytes=self.reads[(path, kinds[1])],
                                 columns=sorted(self.columns.get(path, ())))
                            for path in sorted({path for path, _ in self.reads})])

    def __enter__(self):
        self.began = perf_counter()
        self.token = _CURRENT.set(self)
        return self

    def __exit__(self, *args):
        _CURRENT.reset(self.token)
        for handle in self.handles:
            handle.close()


def current():
    return _CURRENT.get()


def open_source(path):
    meter = current()
    if meter is None:
        return open(path, 'rb')
    reader = _Reader(path, meter)
    meter.handles.append(reader)
    return reader


@contextmanager
def identity_stage():
    meter = current()
    if meter is None:
        yield
    else:
        with meter.stage('identity_verification'):
            yield


class MeasuredParquet:
    def __init__(self, parquet, path):
        self.parquet, self.path = parquet, str(path)

    def __getattr__(self, name):
        return getattr(self.parquet, name)

    def _columns(self, columns):
        current().columns[self.path].update(columns or self.schema_arrow.names)

    def read(self, columns=None, **kwargs):
        self._columns(columns)
        return self.parquet.read(columns=columns, **kwargs)

    def read_row_group(self, index, columns=None, **kwargs):
        self._columns(columns)
        return self.parquet.read_row_group(index, columns=columns, **kwargs)

    def iter_batches(self, *, columns=None, **kwargs):
        self._columns(columns)
        return self.parquet.iter_batches(columns=columns, **kwargs)
