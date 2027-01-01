"""Storage-only generator alternatives; preserve list order and random draws."""
import array
from collections import defaultdict
from itertools import repeat
from pathlib import Path
import tempfile

import numpy as np

DTYPES = {'q': np.int64, 'i': np.int32, 'b': np.int8}


def vector(values=(), code='q'):
    out = array.array(code)
    if isinstance(values, np.ndarray):
        limits = np.iinfo(DTYPES[code])
        if values.size and (values.min() < limits.min or values.max() > limits.max):
            raise OverflowError(f'Values exceed compact {code} storage')
        out.frombytes(np.asarray(values, dtype=DTYPES[code]).tobytes())
    else:
        out.extend(values)
    return out


class DenseISet:
    """The original swap-delete order, with dense integer positions."""
    __slots__ = ('items', 'pos')

    def __init__(self, items=()):
        self.items = array.array('i')
        self.pos = array.array('i')
        for x in items:
            self.add(x)

    def add(self, x):
        if x >= len(self.pos):
            self.pos.extend(repeat(-1, x+1-len(self.pos)))
        if self.pos[x] < 0:
            self.pos[x] = len(self.items)
            self.items.append(x)

    def discard(self, x):
        if x < len(self.pos) and self.pos[x] >= 0:
            i = self.pos[x]
            self.pos[x] = -1
            last = self.items.pop()
            if i < len(self.items):
                self.items[i] = last
                self.pos[last] = i

    def __len__(self):
        return len(self.items)

    def __contains__(self, x):
        return 0 <= x < len(self.pos) and self.pos[x] >= 0


class Ranges:
    """Contiguous lineitem IDs per order, including newly appended orders."""
    def __init__(self, starts, ends):
        self.starts = vector(starts, 'i')
        self.ends = vector(ends, 'i')

    def __getitem__(self, index):
        return range(self.starts[index], self.ends[index])

    def __len__(self):
        return len(self.starts)

    def append(self, ids):
        assert ids and ids == list(range(ids[0], ids[-1]+1))
        self.starts.append(ids[0])
        self.ends.append(ids[-1]+1)


class AppendColumn:
    """Immutable version/static fields stay on disk until the export scan."""
    def __init__(self, directory, code='q'):
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        self.file = tempfile.NamedTemporaryFile(dir=directory, suffix='.column', delete=False)
        self.code = code
        self.buffer = array.array(code)
        self.length = 0

    def __len__(self):
        return self.length

    def append(self, value):
        self.buffer.append(value)
        self.length += 1
        if len(self.buffer) >= 131072:
            self.flush()

    def extend(self, values):
        for value in values:
            self.append(value)

    def flush(self):
        if self.buffer:
            self.buffer.tofile(self.file)
            self.buffer = array.array(self.code)
        self.file.flush()

    def numpy(self):
        self.flush()
        return np.memmap(self.file.name, mode='r', dtype=DTYPES[self.code], shape=(self.length,)) if self.length else np.empty(0,dtype=DTYPES[self.code])


def static_columns(directory):
    return defaultdict(lambda: AppendColumn(directory, 'i'))
