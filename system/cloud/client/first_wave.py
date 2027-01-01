"""The client's side of the first stage: its tasks go to Lambda as answered calls over HTTP/2.

An asynchronous Invoke waits in Lambda's event queue before a worker starts; an answered call (RequestResponse) starts it at
once. The client waits for the query anyway. One HTTP/2 connection carries 128 calls at a time, so the client opens one
connection while it plans and writes the whole stage in one go. A call that is refused, cut or answered with a function error is
sent again by the ordinary asynchronous path, whose failures end the job; the receipt counts these (`resent`).
"""
import base64, hashlib, hmac, json, os, socket, ssl, struct, threading, time
from concurrent.futures import ThreadPoolExecutor
from urllib.parse import quote

HEADERS, RST, SETTINGS, PING, GOAWAY, WINDOW, DATA, CONTINUATION = 1, 3, 4, 6, 7, 8, 0, 9
END_STREAM, END_HEADERS, ACK = 1, 4, 1
STREAMS = 100                       # calls of one connection; the endpoint admits 128
_context = None


def context():
    """One TLS context a process: reading the certificate bundle takes longer than opening a connection."""
    global _context
    if _context is None: c = ssl.create_default_context(); c.set_alpn_protocols(['h2']); _context = c
    return _context


def _integer(n, bits, first=0):
    top = (1 << bits) - 1
    if n < top: return bytes([first | n])
    out = [first | top]; n -= top
    while n >= 128: out.append(n & 127 | 128); n >>= 7
    return bytes(out + [n])


def _text(s): b = s.encode() if isinstance(s, str) else s; return _integer(len(b), 7) + b
def _header(name, value): return b'\x00' + _text(name) + _text(value)                 # a literal the endpoint does not index
def _frame(kind, flags, stream, body=b''): return struct.pack('>I', len(body))[1:] + bytes([kind, flags]) + struct.pack('>I', stream) + body


class Connection:
    """One HTTP/2 connection. `call` queues a request; a thread reads the answers."""

    def __init__(self, host, on_end):
        self.host, self.on_end, self.lock = host, on_end, threading.Lock(); began = time.perf_counter()
        self.sock = socket.create_connection((host, 443), 5); self.sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        self.incoming, self.outgoing = ssl.MemoryBIO(), ssl.MemoryBIO(); self.tls = context().wrap_bio(self.incoming, self.outgoing, server_hostname=host)
        while True:
            try: self.tls.do_handshake(); break
            except ssl.SSLWantReadError:
                self._flush(); data = self.sock.recv(65536)
                if not data: raise ConnectionError('closed during the handshake')
                self.incoming.write(data)
        if self.tls.selected_alpn_protocol() != 'h2': raise ConnectionError('the endpoint did not offer HTTP/2')
        self.sock.settimeout(None)                                        # a task may take minutes; PING frames keep the connection in use
        self.next, self.initial, self.window, self.open, self.closed = 1, 65535, 65535, {}, None; self.buffer = b''
        self._write(b'PRI * HTTP/2.0\r\n\r\nSM\r\n\r\n' + _frame(SETTINGS, 0, 0, struct.pack('>HIHI', 1, 0, 2, 0)) + _frame(WINDOW, 0, 0, struct.pack('>I', 1 << 24)))
        self.greeted = threading.Event(); threading.Thread(target=self._read, daemon=True).start(); self.greeted.wait(5); self.connect_seconds = time.perf_counter() - began
        threading.Thread(target=self._keep, daemon=True).start()

    def _flush(self):
        out = self.outgoing.read()
        if out: self.sock.sendall(out)

    def _write(self, data): self.tls.write(data); self._flush()

    def _room(self, stream, s):
        """What of a request body its windows admit now."""
        out = []
        while s['rest'] and min(s['window'], self.window) > 0:
            n = min(len(s['rest']), s['window'], self.window, 1 << 20); part, s['rest'] = s['rest'][:n], s['rest'][n:]; s['window'] -= n; self.window -= n
            out.append(_frame(DATA, 0 if s['rest'] else END_STREAM, stream, bytes(part)))
        return b''.join(out)

    def call(self, requests):
        """`requests`: (key, header block, body). All of them leave in one write."""
        with self.lock:
            if self.closed: raise ConnectionError(self.closed)
            out = []
            for key, block, body in requests:
                stream, self.next = self.next, self.next + 2; s = self.open[stream] = dict(key=key, rest=memoryview(body), window=self.initial, head=b'', data=[]); out.append(_frame(HEADERS, END_HEADERS, stream, block)); out.append(self._room(stream, s))
            self._write(b''.join(out)); return time.time()

    def _keep(self):
        while not self.closed:
            time.sleep(10)
            with self.lock:
                if self.closed or not self.open: continue
                try: self._write(_frame(PING, 0, 0, b'vivace\0\0'))
                except OSError: pass

    def _read(self):
        try:
            while True:
                data = self.sock.recv(262144)
                with self.lock:
                    if not data: raise ConnectionError('closed by the endpoint')
                    self.incoming.write(data); plain = []
                    while True:
                        try: x = self.tls.read(262144)
                        except ssl.SSLWantReadError: break
                        if not x: raise ConnectionError('closed by the endpoint')
                        plain.append(x)
                    ended = self._frames(b''.join(plain)); self._flush()
                for e in ended: self.on_end(*e)
        except Exception as e:
            with self.lock: self.closed = repr(e); left, self.open = self.open, {}
            self.greeted.set()
            for s in left.values(): self.on_end(s['key'], None, self.closed)

    def _frames(self, data):
        self.buffer += data; at, ended, got = 0, [], 0
        while len(self.buffer) - at >= 9:
            n = int.from_bytes(self.buffer[at:at + 3], 'big')
            if len(self.buffer) - at - 9 < n: break
            kind, flags = self.buffer[at + 3], self.buffer[at + 4]; stream = int.from_bytes(self.buffer[at + 5:at + 9], 'big') & 0x7fffffff; body = self.buffer[at + 9:at + 9 + n]; at += 9 + n; s = self.open.get(stream)
            if kind == SETTINGS and not flags & ACK:
                for i in range(0, n, 6):
                    k, v = struct.unpack_from('>HI', body, i)
                    if k == 4:
                        for x in self.open.values(): x['window'] += v - self.initial
                        self.initial = v
                self._write(_frame(SETTINGS, ACK, 0)); self.greeted.set()
            elif kind == WINDOW:
                more = int.from_bytes(body, 'big') & 0x7fffffff
                if stream == 0: self.window += more
                elif s: s['window'] += more
                out = b''.join(self._room(i, x) for i, x in self.open.items() if x['rest'])
                if out: self._write(out)
            elif kind == PING and not flags & ACK: self._write(_frame(PING, ACK, 0, body))
            elif kind == GOAWAY: raise ConnectionError('GOAWAY ' + body[4:8].hex())
            elif s is None: pass
            elif kind == RST: del self.open[stream]; ended.append((s['key'], None, 'RST_STREAM ' + body.hex()))
            elif kind in (HEADERS, CONTINUATION):
                if kind == HEADERS and flags & 8: raise ConnectionError('padded header')
                s['head'] += body[5:] if kind == HEADERS and flags & 32 else body
            elif kind == DATA: got += n; s['data'].append(body)
            if s is not None and flags & END_STREAM and kind in (DATA, HEADERS): del self.open[stream]; ended.append((s['key'], self._status(s['head']), b''.join(s['data'])))
        self.buffer = self.buffer[at:]
        if got: self._write(_frame(WINDOW, 0, 0, struct.pack('>I', got)))
        return ended

    @staticmethod
    def _status(block):
        """200 if the answer's first field is `:status: 200` (entry 8 of the static table); anything else counts as refused."""
        i = 0
        while i < len(block) and block[i] & 0xe0 == 0x20: i += 1                      # size of the (unused) dynamic table
        return 200 if i < len(block) and block[i] == 0x88 else 0

    def close(self):
        self.closed = self.closed or 'closed by the client'
        try: self.sock.shutdown(socket.SHUT_RDWR)
        except OSError: pass
        self.sock.close()


class Calls:
    """Answered calls of one job."""

    def __init__(self, session, region, connections=1):
        self.host = f'lambda.{region}.amazonaws.com'; self.region = region; self.credentials = session.get_credentials(); self.pool = ThreadPoolExecutor(4); self.wanted = [self.pool.submit(Connection, self.host, self._end) for _ in range(connections)]
        self.lock = threading.Lock(); self.answers, self.failed, self.resend = {}, {}, None; self.changed = threading.Event(); self.closed = False

    def _end(self, key, status, body):
        ok = status == 200
        if ok and body[:1] == b'{' and b'"errorType"' in body:
            try: ok = 'errorType' not in json.loads(body)
            except ValueError: ok = False
        with self.lock:
            if ok: self.answers[key] = time.time()
            else: self.failed[key] = str(body if status is None else (status, bytes(body[:400])))
        self.changed.set()
        if not ok and self.resend and not self.closed: self.pool.submit(self.resend, key)

    def _block(self, function, qualifier, body, kind, now, frozen, signer):
        path = '/2015-03-31/functions/' + quote(function, safe='') + '/invocations'; query = 'Qualifier=' + quote(str(qualifier), safe='') if qualifier else ''; stamp = time.strftime('%Y%m%dT%H%M%SZ', now); scope = f'{stamp[:8]}/{self.region}/lambda/aws4_request'
        mine = [('host', self.host), ('x-amz-date', stamp), ('x-amz-invocation-type', kind)] + ([('x-amz-security-token', frozen.token)] if frozen.token else []); names = ';'.join(k for k, _ in mine)
        text = '\n'.join(['POST', path, query, *(f'{k}:{v}' for k, v in mine), '', names, hashlib.sha256(body).hexdigest()]); text = f'AWS4-HMAC-SHA256\n{stamp}\n{scope}\n' + hashlib.sha256(text.encode()).hexdigest()
        auth = f'AWS4-HMAC-SHA256 Credential={frozen.access_key}/{scope}, SignedHeaders={names}, Signature=' + hmac.new(signer, text.encode(), hashlib.sha256).hexdigest()
        return b'\x83\x87' + _header(':path', path + ('?' + query if query else '')) + _header(':authority', self.host) + b''.join(_header(k, v) for k, v in mine[1:]) + _header('content-length', str(len(body))) + _header('authorization', auth)

    def send(self, items, kind='RequestResponse'):
        """`items`: (key, function, version, body). Returns the instant the last byte was handed to the network."""
        now = time.gmtime(); frozen = self.credentials.get_frozen_credentials(); signer = ('AWS4' + frozen.secret_key).encode()
        for part in (time.strftime('%Y%m%d', now), self.region, 'lambda', 'aws4_request'): signer = hmac.new(signer, part.encode(), hashlib.sha256).digest()
        requests = [(k, self._block(f, v, b, kind, now, frozen, signer), b) for k, f, v, b in items]; done = 0; at = time.time(); parts = [requests[i:i + STREAMS] for i in range(0, len(requests), STREAMS)]
        while len(self.wanted) < len(parts): self.wanted.append(self.pool.submit(Connection, self.host, self._end))
        for part, c in zip(parts, self.wanted):
            try: at = c.result(6).call(part)
            except Exception as e:
                for k, _, _ in part: self._end(k, None, repr(e))
        return at

    def close(self):
        self.closed = True
        for w in self.wanted:
            try: w.result(1).close()
            except Exception: pass
        self.pool.shutdown(wait=False)
