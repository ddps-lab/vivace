"""Dispatch an asynchronous wave of Lambda requests over an HTTP/2 connection."""
import hashlib
import hmac
import json
import os
import socket
import ssl
import struct
import threading
import time
from urllib.parse import quote

DATA, HEADERS, RST, SETTINGS, PING, GOAWAY, WINDOW, CONTINUATION = 0, 1, 3, 4, 6, 7, 8, 9
END_STREAM, END_HEADERS, PADDED, PRIORITY, ACK = 1, 4, 8, 32, 1
STREAMS = 100                   # calls on one connection; the endpoint admits 128
REUSE_SECONDS = 15.             # an environment may have been frozen since: an older connection is not trusted
ANSWER_SECONDS = 2.             # calls without an answer by then are sent again by the ordinary client
_STATUS = {8: 200, 9: 204, 10: 206, 11: 304, 12: 400, 13: 404, 14: 500}     # HPACK's static table
_DIGITS = {'00000': '0', '00001': '1', '00010': '2', '011001': '3', '011010': '4', '011011': '5', '011100': '6',
           '011101': '7', '011110': '8', '011111': '9'}
_tls = None
_tls_lock = threading.Lock()


def _context():
    """One TLS context a process: reading the certificate bundle takes longer than opening a connection."""
    global _tls
    with _tls_lock:
        if _tls is None:
            made = ssl.create_default_context()
            if not made.get_ca_certs():
                # A runtime whose system store is empty: the bundle that the SDK (or its replacement) brings.
                import boto3
                folder = os.path.dirname(os.path.abspath(boto3.__file__))
                roots = os.path.join(folder, 'aws_roots.pem')
                if not os.path.exists(roots):
                    from botocore.httpsession import get_cert_path
                    roots = get_cert_path(True)
                made.load_verify_locations(roots)
            made.set_alpn_protocols(['h2'])
            _tls = made
        return _tls


def _integer(value, bits, first=0):
    top = (1 << bits) - 1
    if value < top:
        return bytes([first | value])
    out, value = [first | top], value - top
    while value >= 128:
        out.append(value & 127 | 128)
        value >>= 7
    return bytes(out + [value])


def _text(value):
    body = value.encode() if isinstance(value, str) else value
    return _integer(len(body), 7) + body


def _header(name, value):
    return b'\x00' + _text(name) + _text(value)         # a literal that neither side indexes


def _frame(kind, flags, stream, body=b''):
    return struct.pack('>I', len(body))[1:] + bytes([kind, flags]) + struct.pack('>I', stream) + body


def status_of(block):
    """The status of a header block whose first field is `:status` (HTTP/2 puts it first); 0 if it cannot be read."""
    at = 0
    while at < len(block) and block[at] & 0xe0 == 0x20:         # a size update of the unused dynamic table
        at += 1
    if at >= len(block):
        return 0
    first = block[at]
    if first & 0x80:
        return _STATUS.get(first & 0x7f, 0)
    name = first & (0x3f if first & 0x40 else 0x0f)
    if name not in _STATUS or at + 1 >= len(block):
        return 0
    size = block[at + 1]
    body = block[at + 2:at + 2 + (size & 0x7f)]
    if size & 0x80:
        bits, digits, code = ''.join(f'{b:08b}' for b in body), '', ''
        for bit in bits:
            code += bit
            if code in _DIGITS and len(digits) < 3:
                digits, code = digits + _DIGITS[code], ''
    else:
        digits = bytes(body).decode('latin1')
    return int(digits) if len(digits) == 3 and digits.isdigit() else 0


def function_error(body):
    """Whether the answer of a synchronous call is Lambda's account of an error in place of the function's report."""
    if b'"errorType"' not in body:
        return False
    try:
        return 'errorType' in json.loads(body)
    except ValueError:
        return True


class Connection:
    """One HTTP/2 connection; `send` writes a wave and waits for its answers."""

    def __init__(self, host, timeout=5.):
        self.host, self.used, self.closed, self.next = host, time.monotonic(), None, 1
        self.lock, self.answered = threading.Lock(), threading.Condition()
        self.window, self.initial, self.buffer, self.open, self.status = 65535, 65535, b'', {}, {}
        self.ended = {}                 # stream -> when its answer came
        self.sock = socket.create_connection((host, 443), timeout)
        self.sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        self.incoming, self.outgoing = ssl.MemoryBIO(), ssl.MemoryBIO()
        self.tls = _context().wrap_bio(self.incoming, self.outgoing, server_hostname=host.encode())        # a text name would import the idna tables
        while True:
            try:
                self.tls.do_handshake()
                break
            except ssl.SSLWantReadError:
                self._flush()
                data = self.sock.recv(65536)
                if not data:
                    raise ConnectionError('closed during the handshake') from None
                self.incoming.write(data)
        if self.tls.selected_alpn_protocol() != 'h2':
            raise ConnectionError('the endpoint did not offer HTTP/2')
        # No dynamic header table and no pushed streams; answers may fill 16 MB before a window update.
        self._write(b'PRI * HTTP/2.0\r\n\r\nSM\r\n\r\n' + _frame(SETTINGS, 0, 0, struct.pack('>HIHI', 1, 0, 2, 0))
                    + _frame(WINDOW, 0, 0, struct.pack('>I', 1 << 24)))
        self.greeted = threading.Event()
        self.sock.settimeout(None)
        threading.Thread(target=self._read, daemon=True).start()
        if not self.greeted.wait(timeout) or self.closed:
            self.close()
            raise ConnectionError(self.closed or 'no answer to the first frames')

    def _flush(self):
        out = self.outgoing.read()
        if out:
            self.sock.sendall(out)

    def _write(self, data):
        self.tls.write(data)
        self._flush()

    def _room(self, stream, body):
        """What of one request body the windows admit now, as frames."""
        out = []
        while body['left'] and min(body['window'], self.window) > 0:
            size = min(len(body['left']), body['window'], self.window, 16384)
            part, body['left'] = body['left'][:size], body['left'][size:]
            body['window'] -= size
            self.window -= size
            out.append(_frame(DATA, 0 if body['left'] else END_STREAM, stream, bytes(part)))
        return b''.join(out)

    def send(self, requests, timeout=ANSWER_SECONDS, times=None):
        """`requests`: (key, header block, body). {key: status} of the calls answered within `timeout`.

        `times`, a dictionary, receives the seconds it took to write the wave and to have its first and last answers."""
        began = time.monotonic()
        with self.lock:
            if self.closed:
                raise ConnectionError(self.closed)
            out, mine = [], {}
            for key, block, body in requests:
                stream, self.next = self.next, self.next + 2
                mine[stream] = key
                entry = self.open[stream] = dict(left=memoryview(body), window=self.initial, head=b'')
                out.append(_frame(HEADERS, END_HEADERS, stream, block))
                out.append(self._room(stream, entry))
            self._write(b''.join(out))
            self.used = time.monotonic()
        written = self.used - began
        limit = time.monotonic() + timeout
        with self.answered:
            while not self.closed and any(stream not in self.status for stream in mine):
                left = limit - time.monotonic()
                if left <= 0:
                    break
                self.answered.wait(left)
            ended = sorted(self.ended.pop(stream) - began for stream in mine if stream in self.ended)
            if times is not None and ended:
                times.update(written=round(written, 4), first=round(ended[0], 4), last=round(ended[-1], 4))
            return {key: self.status.pop(stream) for stream, key in mine.items() if stream in self.status}

    def call(self, requests):
        """Send synchronous calls: {stream: key}; `outcomes` waits for their answers.

        A synchronous call starts its function at once, where an asynchronous one waits in Lambda's event queue first;
        it is answered when the function ends."""
        with self.lock:
            if self.closed:
                raise ConnectionError(self.closed)
            out, mine = [], {}
            for key, block, body in requests:
                stream, self.next = self.next, self.next + 2
                mine[stream] = key
                entry = self.open[stream] = dict(left=memoryview(body), window=self.initial, head=b'', body=[])
                out.append(_frame(HEADERS, END_HEADERS, stream, block))
                out.append(self._room(stream, entry))
            self._write(b''.join(out))
            self.used = time.monotonic()
        return mine

    def outcomes(self, streams, timeout):
        """{key: 202 for a call whose function ended without an error, else another status; 0 without an answer}."""
        limit = time.monotonic() + timeout
        with self.answered:
            while not self.closed and any(stream not in self.status for stream in streams):
                left = limit - time.monotonic()
                if left <= 0:
                    break
                if not self.answered.wait(min(left, 10.)):
                    with self.lock:         # (a connection without traffic is cut after a while)
                        self._write(_frame(PING, 0, 0, b'vivace\0\0'))
            self.used = time.monotonic()
            return {key: self.status.pop(stream, 0) for stream, key in streams.items()}

    def _read(self):
        try:
            while True:
                data = self.sock.recv(262144)
                with self.lock:
                    if not data:
                        raise ConnectionError('closed by the endpoint')
                    self.incoming.write(data)
                    plain = []
                    while True:
                        try:
                            part = self.tls.read(262144)
                        except ssl.SSLWantReadError:
                            break
                        if not part:
                            raise ConnectionError('closed by the endpoint')
                        plain.append(part)
                    self._frames(b''.join(plain))
                    self._flush()
                with self.answered:
                    self.answered.notify_all()
        except Exception as error:  # noqa: BLE001 - every waiter learns that no more answers come
            self.closed = self.closed or repr(error)
            self.greeted.set()
            with self.answered:
                self.answered.notify_all()

    def _frames(self, data):
        self.buffer += data
        at, received = 0, 0
        while len(self.buffer) - at >= 9:
            size = int.from_bytes(self.buffer[at:at + 3], 'big')
            if len(self.buffer) - at - 9 < size:
                break
            kind, flags = self.buffer[at + 3], self.buffer[at + 4]
            stream = int.from_bytes(self.buffer[at + 5:at + 9], 'big') & 0x7fffffff
            body = self.buffer[at + 9:at + 9 + size]
            at += 9 + size
            entry = self.open.get(stream)
            if kind == SETTINGS and not flags & ACK:
                for i in range(0, size, 6):
                    name, value = struct.unpack_from('>HI', body, i)
                    if name == 4:
                        for other in self.open.values():
                            other['window'] += value - self.initial
                        self.initial = value
                self._write(_frame(SETTINGS, ACK, 0))
                self.greeted.set()
            elif kind == WINDOW:
                more = int.from_bytes(body, 'big') & 0x7fffffff
                if stream == 0:
                    self.window += more
                elif entry is not None:
                    entry['window'] += more
                out = b''.join(self._room(i, e) for i, e in self.open.items() if e['left'])
                if out:
                    self._write(out)
            elif kind == PING and not flags & ACK:
                self._write(_frame(PING, ACK, 0, body))
            elif kind == GOAWAY:
                raise ConnectionError('GOAWAY ' + body[4:8].hex())
            elif kind == DATA:
                received += size
                if entry is not None and 'body' in entry:
                    entry['body'].append(body)
            if entry is None:
                continue
            if kind == RST:
                self._end(stream, 0)
            elif kind in (HEADERS, CONTINUATION):
                if flags & PADDED and kind == HEADERS:
                    raise ConnectionError('padded header')
                entry['head'] += body[5:] if kind == HEADERS and flags & PRIORITY else body
            if kind in (DATA, HEADERS) and flags & END_STREAM and stream in self.open:
                self._end(stream, status_of(entry['head']))
        self.buffer = self.buffer[at:]
        if received:
            self._write(_frame(WINDOW, 0, 0, struct.pack('>I', received)))

    def _end(self, stream, status):
        entry = self.open.pop(stream)
        if status == 200 and 'body' in entry:
            status = 500 if function_error(b''.join(entry['body'])) else 202
        self.ended[stream] = time.monotonic()
        self.status[stream] = status

    def close(self):
        self.closed = self.closed or 'closed by this process'
        for action in (lambda: self.sock.shutdown(socket.SHUT_RDWR), self.sock.close):
            try:
                action()
            except OSError:
                pass


def _credentials():
    """(access key, secret, session token) of the function's role."""
    return (os.environ['AWS_ACCESS_KEY_ID'], os.environ['AWS_SECRET_ACCESS_KEY'], os.environ.get('AWS_SESSION_TOKEN'))


def _region():
    return os.environ.get('AWS_REGION') or os.environ.get('AWS_DEFAULT_REGION') or 'us-west-2'


def host():
    return f'lambda.{_region()}.amazonaws.com'


def header_blocks(calls, *, credentials=None, region=None, kind='Event'):
    """[(key, header block, body)] of `calls` (key, function, qualifier, body), signed together with one key and time."""
    access, secret, token = credentials or _credentials()
    region = region or _region()
    name = f'lambda.{region}.amazonaws.com'
    now = time.gmtime()
    day, stamp = time.strftime('%Y%m%d', now), time.strftime('%Y%m%dT%H%M%SZ', now)
    scope = f'{day}/{region}/lambda/aws4_request'
    signer = ('AWS4' + secret).encode()
    for part in (day, region, 'lambda', 'aws4_request'):
        signer = hmac.new(signer, part.encode(), hashlib.sha256).digest()
    out = []
    for key, function, qualifier, body in calls:
        path = '/2015-03-31/functions/' + quote(function, safe='') + '/invocations'
        query = 'Qualifier=' + quote(str(qualifier), safe='') if qualifier else ''
        fields = [('host', name), ('x-amz-date', stamp), ('x-amz-invocation-type', kind)]
        if token:
            fields.append(('x-amz-security-token', token))
        fields.sort()
        names = ';'.join(k for k, _ in fields)
        text = '\n'.join(['POST', path, query, *(f'{k}:{v}' for k, v in fields), '', names, hashlib.sha256(body).hexdigest()])
        text = f'AWS4-HMAC-SHA256\n{stamp}\n{scope}\n' + hashlib.sha256(text.encode()).hexdigest()
        auth = (f'AWS4-HMAC-SHA256 Credential={access}/{scope}, SignedHeaders={names}, Signature='
                + hmac.new(signer, text.encode(), hashlib.sha256).hexdigest())
        block = (b'\x83\x87' + _header(':path', path + ('?' + query if query else '')) + _header(':authority', name)
                 + b''.join(_header(k, v) for k, v in fields if k != 'host') + _header('authorization', auth)
                 + _header('content-length', str(len(body))))
        out.append((key, block, body))
    return out


class _Process:
    """The connections of this process: the environment's next task can use them if it starts soon."""

    def __init__(self):
        self.lock, self.ready = threading.Lock(), []

    def _usable(self):
        now = time.monotonic()
        kept = [c for c in self.ready if not c.closed and now - c.used < REUSE_SECONDS]
        for c in self.ready:
            if c not in kept:
                c.close()
        self.ready = kept
        return kept

    def open(self, count):
        """Have at least `count` connections; called from a background thread while the task computes."""
        with self.lock:
            missing = count - len(self._usable())
        for _ in range(missing):
            made = Connection(host())
            with self.lock:
                self.ready.append(made)

    def call(self, calls):
        """Start `calls` synchronously over the connections that are open now: [(connection, {stream: key})]."""
        with self.lock:
            connections = list(self._usable())
        blocks, sent = header_blocks(calls, kind='RequestResponse') if connections else [], []
        if len(blocks) > STREAMS * len(connections):
            return []
        for i, connection in enumerate(connections):
            part = blocks[i * STREAMS:(i + 1) * STREAMS]
            if part:
                try:
                    sent.append((connection, connection.call(part)))
                except Exception:  # noqa: BLE001 - its calls are sent by the ordinary client
                    connection.close()
        return sent

    def send(self, calls, times=None):
        """{key: status} of `calls`, over the connections that are open now ({} without one)."""
        with self.lock:
            connections = list(self._usable())
        if not connections:
            return {}
        blocks, answers = header_blocks(calls), {}
        parts = [(c, blocks[i * STREAMS:(i + 1) * STREAMS]) for i, c in enumerate(connections)]
        parts = [(c, p) for c, p in parts if p]

        def one(part):
            try:
                return part[0].send(part[1], times=times)
            except Exception:  # noqa: BLE001 - its calls are sent again by the ordinary client
                part[0].close()
                return {}
        if len(parts) == 1:
            return one(parts[0])
        from concurrent.futures import ThreadPoolExecutor
        with ThreadPoolExecutor(max_workers=len(parts)) as pool:
            for found in pool.map(one, parts):
                answers.update(found)
        return answers


PROCESS = _Process()


def connections_for(tasks):
    return -(-tasks // STREAMS)
