"""Bounded mutable version columns; preserve integer values and append order.

No whole-file mmap: a shared LRU bounds both resident cache and address space.
Only storage changes; scenario scheduling and RNG consumption stay in Generator.
"""
import array
from collections import OrderedDict
import os
from pathlib import Path
import tempfile
import numpy as np
from compact_storage import DTYPES


class PageCache:
    def __init__(self, max_bytes=256*1024**2, page_elements=8192):
        self.max_bytes = max_bytes
        self.page_elements = page_elements
        self.pages = OrderedDict()
        self.bytes = self.peak_bytes = 0
        self.reads = self.writes = 0

    def page(self, column, index):
        number = index // self.page_elements
        key = (column, number)
        if key in self.pages:
            entry = self.pages.pop(key)
            self.pages[key] = entry
            return entry, index % self.page_elements
        size = self.page_elements * column.itemsize
        while self.pages and self.bytes + size > self.max_bytes:
            old, entry = self.pages.popitem(last=False)
            self.write(old, entry)
            self.bytes -= len(entry[0])*old[0].itemsize
        values = array.array(column.code)
        data = os.pread(column.fd, size, number*size)
        self.reads += 1
        values.frombytes(data)
        values.extend([0]*(self.page_elements-len(values)))
        entry = [values, False]
        self.pages[key] = entry
        self.bytes += size
        self.peak_bytes = max(self.peak_bytes, self.bytes)
        return entry, index % self.page_elements

    def write(self, key, entry):
        if entry[1]:
            column, number = key
            payload = memoryview(entry[0]).cast('B')
            offset = number*self.page_elements*column.itemsize
            while payload:
                n = os.pwrite(column.fd, payload, offset)
                if n <= 0: raise OSError('Short paged column write')
                payload = payload[n:]; offset += n
            entry[1] = False
            self.writes += 1

    def flush(self, release=False):
        for key, entry in self.pages.items(): self.write(key, entry)
        if release:
            self.pages.clear(); self.bytes = 0


class PagedColumn:
    def __init__(self, directory, code, cache):
        Path(directory).mkdir(parents=True, exist_ok=True)
        self.file = tempfile.NamedTemporaryFile(dir=directory, suffix='.paged', delete=False)
        self.fd = self.file.fileno()
        self.code = code
        self.itemsize = array.array(code).itemsize
        self.cache = cache
        self.length = 0

    def __len__(self): return self.length

    def __getitem__(self, index):
        if index < 0: index += self.length
        if not 0 <= index < self.length: raise IndexError(index)
        entry, offset = self.cache.page(self, index)
        return entry[0][offset]

    def __setitem__(self, index, value):
        if index < 0: index += self.length
        if not 0 <= index < self.length: raise IndexError(index)
        entry, offset = self.cache.page(self, index)
        entry[0][offset] = value; entry[1] = True

    def append(self, value):
        entry, offset = self.cache.page(self, self.length)
        entry[0][offset] = value; entry[1] = True
        self.length += 1

    def extend(self, values):
        for value in values: self.append(value)

    def read_numpy(self, start, count):
        # Caller flushes the shared cache once before a sequential scan.
        if start < 0 or count < 0 or start+count > self.length: raise IndexError((start,count))
        raw = os.pread(self.fd, count*self.itemsize, start*self.itemsize)
        if len(raw) != count*self.itemsize: raise OSError('Short paged column read')
        return np.frombuffer(raw, dtype=DTYPES[self.code])
