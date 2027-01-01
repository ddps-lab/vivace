"""Start of a Vivace worker environment.

The package holds the worker's modules as compiled code (code.bin) and the pages of the native libraries that workers use
(hot.bin). `prepare` runs while Lambda initializes the environment: one thread imports modules, another opens the libraries.
"""
import time
_T = [('module', time.perf_counter())]
def mark(n): _T.append((n, time.perf_counter()))
import gc; gc.disable()          # the modules made here live as long as the process
import marshal, os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
env = os.environ.get
with open(HERE + '/code.idx', 'rb') as _f: CODE = marshal.load(_f)
import json, threading
import importlib.util
from importlib.machinery import ExtensionFileLoader, ModuleSpec


def _extension(name, path):
    spec = importlib.util.spec_from_file_location(name, path, loader=ExtensionFileLoader(name, path))
    module = importlib.util.module_from_spec(spec); spec.loader.exec_module(module)
    return module


ZSTD = _extension('zstandard.backend_c', HERE + '/backend_c.so')
if CODE['python'] != sys.version: CODE['modules'] = {k: v for k, v in CODE['modules'].items() if v[4].startswith(HERE)}      # another runtime: its own standard library
mark('index')


class Bundle:
    """Imports modules from compiled code in the package. The first two frames hold the modules of initialization (without and with the native libraries), any other frame one module."""
    frames = {}

    @classmethod
    def read(cls, number):
        at, size, raw = CODE['frames'][number]
        with open(HERE + '/code.bin', 'rb', buffering=0) as f: f.seek(at); return memoryview(ZSTD.ZstdDecompressor().decompress(f.read(size), max_output_size=raw))

    @classmethod
    def code(cls, name):
        number, at, size, _, _ = CODE['modules'][name]; data = cls.frames.get(number)
        if data is None:
            data = cls.read(number)
            if number < 2: cls.frames[number] = data
        return marshal.loads(data[at:at + size])

    @classmethod
    def find_spec(cls, name, where=None, target=None):
        m = CODE['modules'].get(name)
        if m is None: return None
        spec = ModuleSpec(name, cls, origin=m[4], is_package=bool(m[3])); spec.has_location = True
        if m[3]: spec.submodule_search_locations = [os.path.dirname(m[4])]
        return spec

    @staticmethod
    def create_module(spec): return None

    @classmethod
    def exec_module(cls, module): exec(cls.code(module.__name__), module.__dict__)

    @classmethod
    def get_code(cls, name): return cls.code(name)

    @staticmethod
    def get_source(name):
        try: return open(CODE['modules'][name][4]).read()
        except OSError: return None

    @staticmethod
    def is_package(name): return bool(CODE['modules'][name][3])


class Dataclasses:
    """While the modules load, methods of dataclasses come compiled from the package (by their exact text) and classes get no signature as docstring."""

    @staticmethod
    def begin():
        import dataclasses, inspect
        at, size = CODE['texts']; compiled = marshal.loads(Bundle.frames[0][at:at + size]).get

        class Inspect:
            def __getattr__(self, name): return getattr(inspect, name)
            def signature(self, *a, **k): raise ValueError
        dataclasses.exec = lambda text, scope, names: exec(compiled(text) or text, scope, names); dataclasses.inspect = Inspect()

    @staticmethod
    def end():
        import dataclasses, inspect
        del dataclasses.exec; dataclasses.inspect = inspect


# ---- native libraries --------------------------------------------------------------------------------------------
# The libraries take 219 MB and a worker uses a small part of their pages. The package holds the pages that recorded
# tasks used; a file in memory of the full size gets those and has holes elsewhere. Once a library is opened, its mapping
# is registered with userfaultfd: the kernel stops a thread that touches a hole until a second process has written the
# page there, from the full copy in the object store. The first such page also starts the transfer of the whole copy to
# local storage, which serves later ones in milliseconds. No thread can read a hole as zeros. If the second process ends, so
# does the worker. Where userfaultfd is not available, or opening a library needs a page that the package does not hold (a
# processor that was not recorded), the whole libraries are read from the object store: the process ends, Lambda starts it a
# second time in the same environment, and the file OPENING tells it what happened.
import ctypes, select, struct
OPENING = '/tmp/vivace-opening'                # exists while the libraries are being opened on demand
PAGE, WINDOW = 4096, 64                      # bytes of a page; pages written around a page that was missing
with open(HERE + '/libs.idx', 'rb') as _f: LIB = marshal.load(_f)
FILES = {f['name']: i for i, f in enumerate(LIB['files'])}
_libc = ctypes.CDLL(None, use_errno=True)
_fds = []; _done = set(); _open = set(); _uffd = -1; _have = _ranges = None; _s3 = None


def _ioctl(request, layout, *values):
    b = bytearray(struct.pack(layout, *values)); r = _libc.ioctl(_uffd, ctypes.c_ulong(request), (ctypes.c_char * len(b)).from_buffer(b))
    if r: raise OSError(ctypes.get_errno(), f'userfaultfd request {request:#x}')


def _range(start, stop):
    """Bytes of the full copy in the object store; a transfer that breaks off is started again."""
    import boto3
    from botocore.config import Config
    global _s3
    if _s3 is None: _s3 = boto3.client('s3', config=Config(max_pool_connections=8, connect_timeout=3, read_timeout=5))
    for attempt in range(6):
        try: return _s3.get_object(Bucket=env('OBSERVATION_BUCKET'), Key=env('RT_KEY'), Range=f'bytes={start}-{stop - 1}')['Body'].read()
        except Exception:
            if attempt == 5: raise
            time.sleep(.05 * 2 ** attempt)


def _unpacked(f, n, body):
    """(offset, bytes) of frame `n` of library `f`."""
    import hashlib
    _, _, at, raw, digest = f['frames'][n]
    if hashlib.sha256(body).hexdigest() != digest: raise OSError('a library differs from the package index')
    return at, ZSTD.ZstdDecompressor().decompress(body, max_output_size=raw)


def _frame(f, n): o, size, *_ = f['frames'][n]; return _unpacked(f, n, _range(o, o + size))


class Copy:
    """The full copy on local storage, transferred in parts once a page outside the package has been needed. A function too
    small to spare the memory of the transfer reads single frames."""
    PART = 4 << 20; have = None; whole = int(env('AWS_LAMBDA_FUNCTION_MEMORY_SIZE', '0')) >= 3008

    @classmethod
    def fetch(cls):
        cls.file = os.open('/tmp/vivace-libs', os.O_RDWR | os.O_CREAT | os.O_TRUNC); cls.have = set(); todo = list(range(0, LIB['size'], cls.PART))[::-1]
        def run():
            while todo:
                try: at = todo.pop()
                except IndexError: return
                try: os.pwrite(cls.file, _range(at, min(at + cls.PART, LIB['size'])), at); cls.have.add(at)
                except Exception as e: sys.stderr.write('library copy: ' + repr(e) + '\n')
        for _ in range(8): threading.Thread(target=run, daemon=True).start()

    @classmethod
    def frame(cls, f, n):
        o, size, *_ = f['frames'][n]
        if not cls.whole: return _frame(f, n)
        if cls.have is None: cls.fetch()
        elif all(p in cls.have for p in range(o // cls.PART * cls.PART, o + size, cls.PART)): return _unpacked(f, n, os.pread(cls.file, size, o))
        return _frame(f, n)


def _write_hot(pipe):
    """The recorded pages, from the package; one byte to `pipe` per finished library."""
    import hashlib
    lock = threading.Lock(); frames = list(LIB['hot']); left = {}
    for f in frames:
        for i, _, _ in f[4]: left[i] = left.get(i, 0) + 1

    def run():
        try:
            d = ZSTD.ZstdDecompressor(); file = os.open(HERE + '/hot.bin', os.O_RDONLY)
            while True:
                with lock:
                    if not frames: return
                    at, size, raw, digest, runs = frames.pop(0)
                packed = os.pread(file, size, at)
                if hashlib.sha256(packed).hexdigest() != digest: raise OSError('library pages differ from the package index')
                data = memoryview(d.decompress(packed, max_output_size=raw)); at = 0
                for i, page, count in runs:
                    n = min(count * PAGE, LIB['files'][i]['size'] - page * PAGE)
                    if os.pwrite(_fds[i], data[at:at + n], page * PAGE) != n: raise OSError('short write')
                    at += n
                    with lock: left[i] -= 1; done = not left[i]
                    if done: os.write(pipe, bytes([i]))
        except BaseException as e: sys.stderr.write('library pages: ' + repr(e) + '\n'); os.write(pipe, b'\xff')
    threads = [threading.Thread(target=run) for _ in range(int(env('RT_THREADS', '2')))]
    for t in threads: t.start()
    for t in threads: t.join()


def _write_whole(pipe):
    """Every library, whole, from the object store (no userfaultfd)."""
    from concurrent.futures import ThreadPoolExecutor
    try:
        with ThreadPoolExecutor(8) as p:
            pack = b''.join(p.map(lambda at: _range(at, min(at + Copy.PART, LIB['size'])), range(0, LIB['size'], Copy.PART)))

            def one(i):
                f = LIB['files'][i]
                for n, (o, size, *_) in enumerate(f['frames']): at, data = _unpacked(f, n, pack[o:o + size]); os.pwrite(_fds[i], data, at)
                os.write(pipe, bytes([i]))
            list(p.map(one, range(len(_fds))))
    except BaseException as e: sys.stderr.write('libraries: ' + repr(e) + '\n'); os.write(pipe, b'\xff')


def _serve(ranges):
    """Write missing pages for as long as the worker lives."""
    known = []; frames = {}; poll = select.poll(); poll.register(_uffd, select.POLLIN); poll.register(ranges, select.POLLIN); os.set_blocking(ranges, False)

    def learn():
        """What the worker has said about its libraries, if anything: a fault served in the same round may have read it already."""
        try: got = os.read(ranges, 1 << 16)
        except BlockingIOError: return
        if not got: os._exit(0)                                          # the worker is gone
        for x in struct.iter_unpack('<QQII', got): known.append(x) if x[1] else release(x[2])

    def release(i):
        """Give back the pages that only the opening of library `i` needed; a later touch is served like any missing page."""
        import mmap
        with mmap.mmap(_fds[i], LIB['files'][i]['size'], flags=mmap.MAP_SHARED) as m:
            for first, count in LIB['files'][i]['once']: m.madvise(mmap.MADV_REMOVE, first * PAGE, count * PAGE)

    def missing(address):
        while not (hit := next((x for x in known if x[0] <= address < x[1]), None)): select.select([ranges], [], []); learn()
        start, end, i, first = hit; page = first + (address - start) // PAGE; f = LIB['files'][i]; n = page * PAGE // f['frames'][0][3]; began = time.perf_counter()
        if (i, n) not in frames:
            while len(frames) > (7 if Copy.whole else 0): frames.pop(next(iter(frames)))
            frames[i, n] = Copy.frame(f, n)
        at, data = frames[i, n]; lo = max(page & -WINDOW, at // PAGE, first); hi = min((page & -WINDOW) + WINDOW, -(-(at + len(data)) // PAGE), first + (end - start) // PAGE)
        os.pwrite(_fds[i], memoryview(data)[lo * PAGE - at:min(hi * PAGE - at, len(data))], lo * PAGE); _ioctl(0x8010aa02, 'QQ', start + (lo - first) * PAGE, (hi - lo) * PAGE)
        sys.stderr.write(json.dumps(dict(library_page=page, library=f['name'], seconds=round(time.perf_counter() - began, 4))) + '\n')
    while True:
        for fd, event in poll.poll():
            if fd == ranges: learn()
            else:
                try: got = os.read(_uffd, 32 * 16)
                except BlockingIOError: continue
                for k in range(0, len(got), 32):
                    if got[k] == 0x12: missing(struct.unpack_from('Q', got, k + 16)[0])


def _bind_to(child):
    """If the page process ends, the kernel ends this process too, even while a thread waits for a page with the interpreter's lock."""
    class Action(ctypes.Structure): _fields_ = [('handler', ctypes.c_void_p), ('mask', ctypes.c_ulong * 16), ('flags', ctypes.c_int), ('restorer', ctypes.c_void_p)]
    a = Action(handler=ctypes.cast(_libc._exit, ctypes.c_void_p).value, flags=1)             # SA_NOCLDSTOP
    if _libc.sigaction(17, ctypes.byref(a), None): raise OSError(ctypes.get_errno(), 'sigaction')
    if os.waitpid(child, os.WNOHANG)[0]: raise RuntimeError('the page process ended')


def touch(mib=384):
    """Use memory once, on processors that initialization leaves idle once the pages are written. The first use of a page in
    a new environment costs the host an allocation; when these processes end, the kernel hands the pages to the first task."""
    for _ in range(int(env('AWS_LAMBDA_FUNCTION_MEMORY_SIZE', '0')) // 1769 - 1):                         # one processor stays with the imports
        if os.fork(): continue
        try: _libc.mmap(None, ctypes.c_size_t(mib << 20), 3, 0x8022, -1, ctypes.c_long(0))             # private, anonymous, populated
        finally: os._exit(0)


def start():
    global _uffd, _have, _ranges
    _uffd = -1 if LIB.get('whole') or env('RT_WHOLE') or os.path.exists(OPENING) else _libc.syscall(282, os.O_CLOEXEC | os.O_NONBLOCK)
    if _uffd >= 0:
        try: _ioctl(0xc018aa3f, 'QQQ', 0xaa, 0, 0)
        except OSError: os.close(_uffd); _uffd = -1
    if _uffd < 0: sys.stderr.write('the libraries are read whole\n'); os.makedirs('/tmp/libs', exist_ok=True)
    else: open(OPENING, 'w').close()
    for i, f in enumerate(LIB['files']):
        fd = os.memfd_create(os.path.basename(f['name'])) if _uffd >= 0 else os.open(f'/tmp/libs/{i}', os.O_RDWR | os.O_CREAT | os.O_TRUNC); os.ftruncate(fd, f['size']); _fds.append(fd)
    _have, w = os.pipe()
    if _uffd < 0: threading.Thread(target=_write_whole, args=(w,), daemon=True).start(); return
    r, _ranges = os.pipe(); child = os.fork()
    if child == 0:
        try:
            os.close(_have); os.close(_ranges); _write_hot(w); os.close(w)
            _libc.signal(17, ctypes.c_void_p(1))                         # ended helpers leave no zombies
            if env('RT_TOUCH', '1') != '0': touch()
            _serve(r)
        except BaseException as e: sys.stderr.write('library pages: ' + repr(e) + '\n')
        finally: os._exit(1)
    os.close(w); os.close(r); _bind_to(child)


def path(name):
    i = FILES[name]
    if _uffd >= 0 and i not in _done and not LIB['files'][i]['pages']:    # never opened by a recorded task: written whole
        for n in range(len(LIB['files'][i]['frames'])): at, data = _frame(LIB['files'][i], n); os.pwrite(_fds[i], data, at)
        LIB['files'][i]['pages'] = [[0, -(-LIB['files'][i]['size'] // PAGE)]]; _done.add(i)
    while i not in _done:
        got = os.read(_have, 64)
        if not got or 255 in got: raise RuntimeError('the library pages could not be written')
        _done.update(got)
    return f'/proc/self/fd/{_fds[i]}' if _uffd >= 0 else f'/tmp/libs/{i}'


def _extents(fd):
    out = []; at = 0
    while True:
        try: s = os.lseek(fd, at, os.SEEK_DATA)
        except OSError: return out
        at = os.lseek(fd, s, os.SEEK_HOLE); out.append([s // PAGE, -(-(at - s) // PAGE)])


def open_libraries(names):
    """Open libraries and register their mappings before anything else runs in them."""
    paths = [path(n) for n in names]; mark('pages of ' + names[0].split('/')[0])
    for p in paths: ctypes.CDLL(p)
    if _uffd < 0: _open.update(names); return
    index = {'/memfd:' + os.path.basename(n): FILES[n] for n in names}; found = []
    with open('/proc/self/maps') as maps:
        for line in maps:
            if '/memfd:' not in line: continue
            f = line.split(); i = index.get(f[5])
            if i is not None: a, b = f[0].split('-'); found.append((int(a, 16), int(b, 16), i, int(f[2], 16) // PAGE))
    os.write(_ranges, b''.join(struct.pack('<QQII', *x) for x in found))
    for a, b, _, _ in found: _ioctl(0xc020aa00, 'QQQQ', a, b - a, 1, 0)
    for n in names:                                                      # a page the loader itself touched would have been read as zeros
        i = FILES[n]
        if _extents(_fds[i]) != LIB['files'][i]['pages']: raise RuntimeError('opening ' + n + ' touched a page that is not in the package')
    os.write(_ranges, b''.join(struct.pack('<QQII', 0, 0, FILES[n], 0) for n in names)); _open.update(names)


ARROW = ['pyarrow/' + n for n in LIB['arrow']]
POLARS = ['_polars_runtime_32/_polars_runtime.abi3.so']


class Native:
    """Extension modules whose files are in memory; the libraries they link are opened first."""
    names = {n.replace('/', '.').split('.cpython')[0].replace('.abi3.so', ''): n for n in FILES if '.so.2200' not in n}
    unused = {'pyarrow._azurefs', 'pyarrow._gcsfs', 'pyarrow._hdfs', 'pyarrow._s3fs'}      # pyarrow.fs does without them; the worker reads through its own client
    ready = {'arrow': threading.Event(), 'polars': threading.Event()}; failed = None

    @classmethod
    def open(cls):
        """Run by a thread while the main thread imports modules: the loader works without the interpreter's lock."""
        try:
            Bundle.frames[1] = Bundle.read(1); mark('late code')
            for what, names in (('arrow', ARROW), ('polars', POLARS)): open_libraries(names); mark(what + ' opened'); cls.ready[what].set()
            if _uffd >= 0: os.unlink(OPENING)
        except BaseException as e:
            if _uffd >= 0: sys.stderr.write('opening the libraries: ' + repr(e) + '\n'); sys.stderr.flush(); os._exit(1)
            cls.failed = e; [x.set() for x in cls.ready.values()]

    @classmethod
    def wait(cls, what):
        cls.ready[what].wait()
        if cls.failed: raise cls.failed

    @classmethod
    def find_spec(cls, name, where=None, target=None):
        if name in cls.unused: raise ImportError(name + ' is not part of the worker package', name=name)
        n = cls.names.get(name)
        if n is None: return None
        cls.wait('arrow' if name.startswith('pyarrow') else 'polars')
        if n not in _open: open_libraries([n])
        p = path(n)
        return importlib.util.spec_from_file_location(name, p, loader=ExtensionFileLoader(name, p))


sys.meta_path.insert(0, Native); sys.meta_path.insert(0, Bundle)


TASKS = ['vivace.' + m for m in ('observation_exec.s3_store', 'observation_exec.dispatch', 'observation_exec.dispatch_pacing', 'observation_exec.width_contracts', 'observation_exec.row_group_time', 'observation_exec.plain_binding', 'observation_exec.graph_codec', 'observation_exec.leaf_batching', 'observation_exec.time_tiling', 'observation_exec.time_exchange', 'observation_exec.compact_join', 'carriers')]     # imported by most tasks


def prepare():
    start(); mark('fork')
    threading.Thread(target=Native.open, daemon=True).start()
    import boto3; mark('boto3')
    Dataclasses.begin()
    for m in CODE['early']:
        if m not in sys.modules: importlib.import_module(m)
    mark('early modules'); Native.wait('arrow'); mark('arrow libraries')
    import pyarrow, pyarrow.compute, pyarrow.parquet; mark('pyarrow')
    Native.wait('polars'); mark('polars library')
    import polars; mark('polars')
    import vivace.observation_exec.async_backend as ab
    ab.shared_clients()
    from vivace.observation_exec import prewarm
    for m in (*prewarm.TASK_MODULES, *TASKS): importlib.import_module(m)
    Dataclasses.end(); mark('worker')


prepare(); Bundle.frames.clear()
gc.enable(); gc.freeze()
from vivace.observation_exec.async_backend import lambda_handler as _worker
_first = True


def handler(event, context):
    global _first
    if _first:
        _first = False
        base = _T[0][1]; print(json.dumps(dict(cold_boot={n: round(p - base, 4) for n, p in _T}, lambda_request_id=context.aws_request_id)), flush=True)
    return _worker(event, context)
