"""One file of a catalog directory: a pickle whose arrays stay in the file.

The numeric arrays of a table are written beside the pickle, each at an aligned offset, and
a reader maps the file: opening a table costs its Python objects, and a page of an array is
read when a query first looks at it.  Nothing here depends on a query.  The mapping is
private, so an array taken from it can be changed without changing the file.

    magic | number of arrays | bytes of the pickle | bytes of every array | pickle | arrays
"""
import mmap
import os
import pickle
import struct

MAGIC = b'VVCAT\x00\x001'
SUFFIX = '.vcat'
ALIGN = 64


def _up(position):
    return -(-position // ALIGN) * ALIGN


def write(path, value):
    """Write atomically: a reader sees the previous file or the whole new one."""
    arrays = []
    body = pickle.dumps(value, protocol=5, buffer_callback=arrays.append)
    raw = [a.raw() for a in arrays]
    head = MAGIC + struct.pack('<%dQ' % (2 + len(raw)), len(raw), len(body), *(len(r) for r in raw))
    temporary = '%s.%d.tmp' % (path, os.getpid())
    with open(temporary, 'wb') as stream:
        stream.write(head)
        stream.write(body)
        position = len(head) + len(body)
        for r in raw:
            stream.write(b'\0' * (_up(position) - position))
            stream.write(r)
            position = _up(position) + len(r)
    os.replace(temporary, path)
    for a in arrays:
        a.release()


def read(path):
    with open(path, 'rb') as stream:
        size = os.fstat(stream.fileno()).st_size
        if size < len(MAGIC) + 16:
            raise ValueError('Truncated catalog file')
        view = memoryview(mmap.mmap(stream.fileno(), 0, access=mmap.ACCESS_COPY))
    if bytes(view[:len(MAGIC)]) != MAGIC:
        raise ValueError('Unknown catalog file format')
    count, body = struct.unpack_from('<2Q', view, len(MAGIC))
    begin = len(MAGIC) + 8 * (2 + count)
    if begin + body > size:
        raise ValueError('Truncated catalog file')
    lengths = struct.unpack_from('<%dQ' % count, view, len(MAGIC) + 16)
    position, arrays = begin + body, []
    for length in lengths:
        first = _up(position)
        position = first + length
        arrays.append(view[first:position])
    if position > size:
        raise ValueError('Truncated catalog file')
    return pickle.loads(view[begin:begin + body], buffers=arrays)
