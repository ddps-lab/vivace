"""The AWS calls of a Vivace worker under boto3's names, with boto3's arguments and results.

A worker reads and writes objects, keeps job records and invokes the next stage. boto3 imports about 340 modules and
builds each client from its service model, a large part of the start of a new environment; this module sends the same
requests itself. It covers exactly the operations below; another service or operation raises NotImplementedError.
Kept from botocore: SigV4, retries with its limits and back-off, one idempotency token over the attempts of a
transaction, CRC32 of uploads and of DynamoDB answers, and ClientError with the service's own fields.
"""
import _socket, base64, hashlib, hmac, json, os, random, re, select, socket, ssl, threading, time, zlib
from types import SimpleNamespace

from botocore.exceptions import ClientError, IncompleteReadError

_ROOTS = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'aws_roots.pem')       # Amazon Trust Services


class _Broken(ConnectionError):
    """An answer that does not follow HTTP or ends early."""


_DROPPED = (ConnectionError, ssl.SSLError, TimeoutError, OSError)
_THROTTLED = {'ProvisionedThroughputExceededException', 'ThrottlingException', 'Throttling', 'ThrottledException', 'RequestThrottledException', 'RequestThrottled', 'TooManyRequestsException',
              'RequestLimitExceeded', 'BandwidthLimitExceeded', 'LimitExceededException', 'SlowDown', 'PriorRequestNotComplete', 'EC2ThrottledException', 'TransactionInProgressException', 'RequestTimeout'}
_context = None
_lock = threading.Lock()
_keys = {}


def _tls():
    global _context
    with _lock:
        if _context is None: _context = ssl.create_default_context(cafile=_ROOTS if os.path.exists(_ROOTS) else None)
        return _context


_PLAIN = frozenset(b'ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789-_.~')


def quote(text, safe=''):
    """Percent-encoding as SigV4 defines it."""
    data = text.encode(); keep = _PLAIN | frozenset(safe.encode())
    return text if keep.issuperset(data) else ''.join(chr(b) if b in keep else '%%%02X' % b for b in data)


def _region(): return os.environ.get('AWS_REGION') or os.environ.get('AWS_DEFAULT_REGION') or 'us-west-2'


def _signed(service, region, method, host, path, query, headers, body_hash, session=None):
    """`headers` with SigV4: the host and every x-amz header are signed."""
    now = time.gmtime(); day = time.strftime('%Y%m%d', now); stamp = time.strftime('%Y%m%dT%H%M%SZ', now); identity, secret, token = session or (os.environ['AWS_ACCESS_KEY_ID'], os.environ['AWS_SECRET_ACCESS_KEY'], os.environ.get('AWS_SESSION_TOKEN'))
    headers['X-Amz-Date'] = stamp
    if token: headers['X-Amz-S3session-Token' if session else 'X-Amz-Security-Token'] = token
    if service in ('s3', 's3express'): headers['X-Amz-Content-Sha256'] = body_hash
    mine = sorted([('host', host)] + [(k.lower(), str(v).strip()) for k, v in headers.items() if k.lower().startswith('x-amz-')]); names = ';'.join(k for k, _ in mine); scope = f'{day}/{region}/{service}/aws4_request'
    text = '\n'.join([method, path, query, *(f'{k}:{v}' for k, v in mine), '', names, body_hash])
    key = _keys.get((secret, scope))
    if key is None:
        key = ('AWS4' + secret).encode()
        for part in (day, region, service, 'aws4_request'): key = hmac.new(key, part.encode(), hashlib.sha256).digest()
        _keys.clear() if len(_keys) > 16 else None; _keys[secret, scope] = key
    text = f'AWS4-HMAC-SHA256\n{stamp}\n{scope}\n' + hashlib.sha256(text.encode()).hexdigest()
    headers['Authorization'] = f"AWS4-HMAC-SHA256 Credential={identity}/{scope}, SignedHeaders={names}, Signature=" + hmac.new(key, text.encode(), hashlib.sha256).hexdigest()
    return headers


def _dial(host, connect_timeout, read_timeout):
    """A TLS connection. The name is given as bytes: as text, Python would load its tables for international names."""
    name = host.encode('ascii'); error = None
    for family, kind, protocol, _, address in _socket.getaddrinfo(name, 443, 0, _socket.SOCK_STREAM):
        s = socket.socket(family, kind, protocol)
        try:
            s.settimeout(connect_timeout); s.connect(address); s.setsockopt(_socket.IPPROTO_TCP, _socket.TCP_NODELAY, 1)
            t = _tls().wrap_socket(s, server_hostname=name); t.settimeout(read_timeout); return t
        except OSError as e: s.close(); error = e
    raise error or OSError('no address for ' + host)


class _Headers(dict):
    """Header fields by lower-case name."""
    def get(self, name, default=None): return dict.get(self, name.lower(), default)
    def __getitem__(self, name): return dict.__getitem__(self, name.lower())


class _Answer:
    """One HTTP/1.1 answer on a connection: its body has a stated length, comes in chunks, or lasts until the connection ends."""

    def __init__(self, stream):
        while True:
            line = stream.readline(65537)
            if not line: raise _Broken('the connection ended before an answer')
            try: version, status, *reason = line.split(None, 2); self.status = int(status)
            except ValueError: raise _Broken('not an HTTP answer: %r' % line[:80]) from None
            fields = self.headers = _Headers()
            while (line := stream.readline(65537)) not in (b'\r\n', b'\n'):
                if not line: raise _Broken('the connection ended inside the header')
                name, _, value = line.partition(b':'); fields[name.strip().lower().decode('latin1')] = value.strip().decode('latin1')
            if self.status >= 200: break
        self.reason = reason[0].strip().decode('latin1') if reason else ''; self._stream = stream; self._chunked = 'chunked' in (fields.get('transfer-encoding') or '').lower(); length = fields.get('content-length')
        self.length = 0 if self.status in (204, 304) else None if self._chunked or length is None else int(length); self.left = self.length
        self.will_close = version == b'HTTP/1.0' or 'close' in (fields.get('connection') or '').lower() or self.length is None and not self._chunked; self._ended = self.length == 0; self._chunk = 0

    def isclosed(self): return self._ended

    def read(self, amt=None):
        """At most `amt` bytes; everything that is left without it. b'' at the end."""
        if self._ended: return b''
        if self._chunked: return self._read_chunks(amt)
        want = self.left if amt is None else amt if self.left is None else min(amt, self.left); data = self._stream.read(want) if want is not None else self._stream.read()
        if self.left is None: self._ended = amt is None or len(data) < amt
        else: self.left -= len(data); self._ended = self.left == 0 or len(data) < want
        return data

    def _read_chunks(self, amt):
        out = []; need = amt
        while need is None or need > 0:
            if not self._chunk:
                try: self._chunk = int(self._stream.readline(65537).split(b';')[0], 16)
                except ValueError: raise _Broken('the connection ended between chunks') from None
                if not self._chunk:
                    while self._stream.readline(65537) not in (b'\r\n', b'\n', b''): pass
                    self._ended = True; break
            data = self._stream.read(self._chunk if need is None else min(need, self._chunk))
            if not data: raise _Broken('the connection ended inside a chunk')
            out.append(data); self._chunk -= len(data); need = None if need is None else need - len(data)
            if not self._chunk: self._stream.read(2)
        return b''.join(out)


class _Connection:
    __slots__ = 'sock', 'stream'

    def __init__(self, sock): self.sock = sock; self.stream = sock.makefile('rb', 65536)

    def request(self, method, target, host, headers, body):
        head = f'{method} {target} HTTP/1.1\r\nHost: {host}\r\n' + ''.join(f'{k}: {v}\r\n' for k, v in headers.items()) + '\r\n'
        if body and len(body) > 65536: self.sock.sendall(head.encode('latin1')); self.sock.sendall(body)
        else: self.sock.sendall(head.encode('latin1') + (body or b''))
        return _Answer(self.stream)

    def close(self):
        for x in (self.stream, self.sock):
            try: x.close()
            except OSError: pass


_ahead = {}


def open_ahead(host, count):
    """Open connections that the first requests to `host` will take."""
    waiting = _ahead.setdefault(host, [])
    for _ in range(count):
        try: waiting.append(_Connection(_dial(host, 5, 60)))
        except OSError: return


class _Pool:
    """Open connections to one host, the most recently used first."""

    def __init__(self, host, config):
        self.host = host; self.free = []; self.lock = threading.Lock(); self.limit = int(getattr(config, 'max_pool_connections', None) or 10)
        self.connect_timeout = float(getattr(config, 'connect_timeout', None) or 60); self.read_timeout = float(getattr(config, 'read_timeout', None) or 60)

    def take(self):
        while True:
            with self.lock: c = self.free.pop() if self.free else None
            if c is None:
                try: c = _ahead[self.host].pop()
                except (KeyError, IndexError): return None
                c.sock.settimeout(self.read_timeout)
            p = select.poll(); p.register(c.sock, select.POLLIN)
            if not p.poll(0): return c                                                            # readable while idle: the peer closed it
            c.close()

    def give(self, c):
        with self.lock:
            if len(self.free) < self.limit: self.free.append(c); return
        c.close()

    def open(self): return _Connection(_dial(self.host, self.connect_timeout, self.read_timeout))

    def send(self, method, target, headers, body):
        c = self.take() or self.open()
        try: return c, c.request(method, target, self.host, headers, body)
        except BaseException: c.close(); raise


class StreamingBody:
    """The body of an answer. Its connection returns to the pool once the body has been read."""

    def __init__(self, pool, connection, response):
        self._pool, self._connection, self._response = pool, connection, response; self._size = response.length; self._read = 0

    def _done(self):
        c, self._connection = self._connection, None
        if c is not None: self._pool.give(c) if not self._response.will_close else c.close()

    def read(self, amt=None):
        if self._connection is None: return b''
        data = self._response.read(None if amt is None or amt < 0 else amt); self._read += len(data)
        if self._size is None:
            if self._response.isclosed(): self._done()
        elif self._read >= self._size: self._done()
        elif not data and amt != 0 or amt is None: self.close(); raise IncompleteReadError(actual_bytes=self._read, expected_bytes=self._size)
        return data

    def iter_chunks(self, chunk_size=1024):
        while chunk := self.read(chunk_size): yield chunk

    __iter__ = iter_chunks

    def close(self):
        c, self._connection = self._connection, None
        if c is not None: c.close()


class _Events:
    """The two hooks the request meter uses."""

    def __init__(self): self.before, self.after = [], []

    def register(self, name, handler, unique_id=None):
        if name.startswith('before-parameter-build.'): self.before.append(handler)
        elif name.startswith('after-call.'): self.after.append(handler)
        else: raise NotImplementedError(name)


def _model(name, *members): return SimpleNamespace(name=name, input_shape=SimpleNamespace(members=members))


class _Client:
    service = ''; attempts = 5; base = 1.0
    models = {}

    def __init__(self, config=None, region=None):
        self.region = region or _region(); host = f'{self.service}.{self.region}.amazonaws.com'; retries = getattr(config, 'retries', None) or {}
        self.attempts = int(retries.get('total_max_attempts') or (retries['max_attempts'] + 1 if 'max_attempts' in retries else self.attempts)); self.config = config; self.pools = {}
        self.meta = SimpleNamespace(events=_Events(), service_model=SimpleNamespace(service_name=self.service), region_name=self.region, endpoint_url='https://' + host, config=config)

    def _pool(self, host):
        p = self.pools.get(host)
        if p is None:
            with _lock: p = self.pools.setdefault(host, _Pool(host, self.config))
        return p

    def close(self):
        for p in self.pools.values():
            while (c := p.take()) is not None: c.close()

    def _call(self, name, params, build, parse, stream=False):
        """One operation: `build(params)` gives (method, host, path, query, headers, body, body hash), `parse(response, body)` the result."""
        model = self.models[name]; context = {}
        for h in self.meta.events.before: h(params=params, model=model, context=context)
        method, host, path, query, headers, body, digest = build(params); pool = self._pool(host); target = path + ('?' + query if query else '')
        for attempt in range(self.attempts):
            last = attempt == self.attempts - 1
            try:
                c, r = pool.send(method, target, self._sign(method, host, path, query, dict(headers), digest), body)
                if r.status < 300 and stream: data = None; answer = StreamingBody(pool, c, r)
                else:
                    try: data = r.read()
                    except BaseException: c.close(); raise
                    pool.give(c) if not r.will_close else c.close()
                meta = dict(RequestId=r.headers.get('x-amz-request-id') or r.headers.get('x-amzn-RequestId'), HTTPStatusCode=r.status, HTTPHeaders=dict(r.headers), RetryAttempts=attempt)
                if r.status < 300: out = parse(r, answer if data is None else data)
                else: out = self._error(r, data)
            except _DROPPED:
                if last: raise
                self._sleep(attempt); continue
            out['ResponseMetadata'] = meta; error = out.get('Error')
            if error and not last and (r.status in (500, 502, 503, 504, 429) or error.get('Code') in _THROTTLED): self._sleep(attempt); continue
            for h in self.meta.events.after: h(parsed=out, model=model, context=context, http_response=None)
            if error: raise ClientError(out, name)
            return out

    def _sign(self, method, host, path, query, headers, digest): return _signed(self.service, self.region, method, host, path, query, headers, digest)

    def _sleep(self, attempt): time.sleep(min(20., random.random() * self.base * 2 ** attempt))


_sessions = {}
_session_lock = threading.Lock()


class _S3(_Client):
    service = 's3'
    models = {n: _model(n) for n in ('GetObject', 'PutObject', 'CreateMultipartUpload', 'UploadPart', 'CompleteMultipartUpload', 'AbortMultipartUpload')}

    def _build(self, method, headers=None, body=None, **query):
        def build(p):
            q = '&'.join(f"{quote(k, safe='-_.~')}={quote(str(v), safe='-_.~')}" for k, v in sorted(query.items())); h = dict(headers or {})
            if body is not None: h['Content-Length'] = str(len(body))
            return method, self._host(p['Bucket']), '/' + quote(p['Key'], safe='/-_.~'), q, h, body, 'UNSIGNED-PAYLOAD'
        return build

    def _host(self, bucket):
        zone = bucket[:-6].rpartition('--')[2] if bucket.endswith('--x-s3') else None                # a directory bucket names its zone
        return f'{bucket}.s3express-{zone}.{self.region}.amazonaws.com' if zone else f'{bucket}.s3.{self.region}.amazonaws.com'

    def _sign(self, method, host, path, query, headers, digest):
        if '.s3express-' not in host: return super()._sign(method, host, path, query, headers, digest)
        return _signed('s3express', self.region, method, host, path, query, headers, digest, self._session(host))

    def _session(self, host):
        """The keys of a directory bucket: S3 gives them for five minutes, and one request a minute before that asks for new ones."""
        held = _sessions.get(host)
        if held is None or held[1] < time.time():
            with _session_lock:
                held = _sessions.get(host)
                if held is None or held[1] < time.time():
                    pool = self._pool(host); headers = _signed('s3express', self.region, 'GET', host, '/', 'session=', {}, 'UNSIGNED-PAYLOAD')
                    c, r = pool.send('GET', '/?session=', headers, None); data = r.read(); pool.give(c) if not r.will_close else c.close()
                    if r.status != 200: raise ClientError(self._error(r, data), 'CreateSession')
                    f = lambda t: re.search(f'<{t}>(.*?)</{t}>', data.decode(), re.S)[1]
                    held = _sessions[host] = (f('AccessKeyId'), f('SecretAccessKey'), f('SessionToken')), time.time() + 240
        return held[0]

    def head_bucket(self, Bucket):
        """Used to have the first request to a directory bucket find its session and a connection (s3_store.open_ahead)."""
        self._session(self._host(Bucket)); return {}

    @staticmethod
    def _error(r, data):
        text = data.decode('utf8', 'replace'); f = lambda t: (m := re.search(f'<{t}>(.*?)</{t}>', text, re.S)) and m[1]
        return dict(Error=dict(Code=f('Code') or str(r.status), Message=f('Message') or r.reason))

    @staticmethod
    def _only(params, *names):
        if extra := set(params) - set(names): raise NotImplementedError('S3 arguments: ' + ', '.join(sorted(extra)))

    @staticmethod
    def _crc(body): return {'X-Amz-Checksum-Crc32': base64.b64encode(zlib.crc32(body).to_bytes(4, 'big')).decode(), 'X-Amz-Sdk-Checksum-Algorithm': 'CRC32'}

    def get_object(self, **p):
        self._only(p, 'Bucket', 'Key', 'Range', 'IfMatch'); h = {k: p[n] for n, k in (('Range', 'Range'), ('IfMatch', 'If-Match')) if p.get(n) is not None}

        def parse(r, body):
            out = dict(Body=body, ETag=r.headers.get('ETag'), ContentLength=r.length)
            if r.headers.get('Content-Range'): out['ContentRange'] = r.headers['Content-Range']
            return out
        return self._call('GetObject', p, self._build('GET', h), parse, stream=True)

    def put_object(self, **p):
        self._only(p, 'Bucket', 'Key', 'Body'); body = p.get('Body', b''); body = body.encode() if isinstance(body, str) else body if isinstance(body, bytes) else bytes(body)
        return self._call('PutObject', p, self._build('PUT', self._crc(body), body), lambda r, d: dict(ETag=r.headers.get('ETag')))

    def create_multipart_upload(self, **p):
        self._only(p, 'Bucket', 'Key', 'ChecksumAlgorithm'); h = {'X-Amz-Checksum-Algorithm': p['ChecksumAlgorithm']} if p.get('ChecksumAlgorithm') else {}
        return self._call('CreateMultipartUpload', p, self._build('POST', h, b'', uploads=''), lambda r, d: dict(UploadId=re.search(rb'<UploadId>(.*?)</UploadId>', d)[1].decode(), Bucket=p['Bucket'], Key=p['Key']))

    def upload_part(self, **p):
        self._only(p, 'Bucket', 'Key', 'UploadId', 'PartNumber', 'Body', 'ChecksumAlgorithm'); body = p['Body'] if isinstance(p['Body'], bytes) else bytes(p['Body'])

        def parse(r, d):
            out = dict(ETag=r.headers.get('ETag'))
            if r.headers.get('x-amz-checksum-crc32'): out['ChecksumCRC32'] = r.headers['x-amz-checksum-crc32']
            return out
        return self._call('UploadPart', p, self._build('PUT', self._crc(body), body, partNumber=p['PartNumber'], uploadId=p['UploadId']), parse)

    def complete_multipart_upload(self, **p):
        self._only(p, 'Bucket', 'Key', 'UploadId', 'MultipartUpload'); fields = ('ETag', 'PartNumber', 'ChecksumCRC32')
        body = ('<CompleteMultipartUpload xmlns="http://s3.amazonaws.com/doc/2006-03-01/">' + ''.join('<Part>' + ''.join(f'<{k}>{str(x[k]).replace("&", "&amp;").replace("<", "&lt;")}</{k}>' for k in fields if x.get(k) is not None) + '</Part>' for x in p['MultipartUpload']['Parts']) + '</CompleteMultipartUpload>').encode()

        def parse(r, d):                                                 # S3 may answer 200 and report a failure in the body
            if b'<Error>' in d: return self._error(r, d)
            m = re.search(rb'<ETag>(.*?)</ETag>', d); return dict(ETag=m and m[1].decode().replace('&quot;', '"'))
        return self._call('CompleteMultipartUpload', p, self._build('POST', {'Content-Type': 'application/xml'}, body, uploadId=p['UploadId']), parse)

    def abort_multipart_upload(self, **p):
        self._only(p, 'Bucket', 'Key', 'UploadId'); return self._call('AbortMultipartUpload', p, self._build('DELETE', uploadId=p['UploadId']), lambda r, d: {})


def _plain(value):
    if isinstance(value, (bytes, bytearray)): return base64.b64encode(value).decode()
    if hasattr(value, 'value'): return base64.b64encode(value.value).decode()                       # boto3's Binary
    if isinstance(value, (set, frozenset)): return sorted(value)
    raise TypeError(type(value).__name__)


def _binary(o):
    if isinstance(o, dict): return {k: base64.b64decode(v) if k == 'B' and isinstance(v, str) else [base64.b64decode(x) for x in v] if k == 'BS' else _binary(v) for k, v in o.items()}
    return [_binary(x) for x in o] if isinstance(o, list) else o


class _DynamoDb(_Client):
    service = 'dynamodb'; attempts = 10; base = .05
    models = {n: _model(n, 'ReturnConsumedCapacity') for n in ('GetItem', 'PutItem', 'UpdateItem', 'DeleteItem', 'Query', 'BatchGetItem', 'BatchWriteItem', 'TransactWriteItems')}

    @staticmethod
    def _error(r, data):
        try: j = _binary(json.loads(data))
        except ValueError: j = {}
        code = str(j.pop('__type', '') or r.status).split('#')[-1].split(':')[0]; message = j.pop('message', None) or j.get('Message') or ''
        return dict({k: v for k, v in j.items() if k != 'Message'}, Error=dict(Code=code, Message=message), **({'Message': message} if 'CancellationReasons' in j else {}))

    def _send(self, name, p):
        host = f'dynamodb.{self.region}.amazonaws.com'

        def build(p):
            body = json.dumps(p, separators=(',', ':'), default=_plain).encode()
            return 'POST', host, '/', '', {'X-Amz-Target': 'DynamoDB_20120810.' + name, 'Content-Type': 'application/x-amz-json-1.0', 'Content-Length': str(len(body)), 'Accept-Encoding': 'identity'}, body, hashlib.sha256(body).hexdigest()

        def parse(r, d):
            crc = r.headers.get('x-amz-crc32')
            if crc and int(crc) != zlib.crc32(d): raise _Broken('The DynamoDB answer differs from its checksum')
            j = json.loads(d); return _binary(j) if b'"B"' in d or b'"BS"' in d else j
        return self._call(name, p, build, parse)

    def get_item(self, **p): return self._send('GetItem', p)
    def put_item(self, **p): return self._send('PutItem', p)
    def update_item(self, **p): return self._send('UpdateItem', p)
    def delete_item(self, **p): return self._send('DeleteItem', p)
    def query(self, **p): return self._send('Query', p)
    def batch_get_item(self, **p): return self._send('BatchGetItem', p)
    def batch_write_item(self, **p): return self._send('BatchWriteItem', p)

    def transact_write_items(self, **p):
        p.setdefault('ClientRequestToken', '%032x' % random.SystemRandom().getrandbits(128)); return self._send('TransactWriteItems', p)


class _Table:
    """boto3's Table resource: plain values in and out."""

    def __init__(self, name, client):
        from boto3.dynamodb.types import TypeDeserializer, TypeSerializer
        self.name = self.table_name = name; self.meta = SimpleNamespace(client=client); self._in = TypeSerializer().serialize; self._out = TypeDeserializer().deserialize

    def _item(self, item): return {k: self._out(v) for k, v in item.items()}

    def _run(self, method, p):
        p = {'TableName': self.name, **p}
        for k in ('Item', 'Key', 'ExpressionAttributeValues', 'ExclusiveStartKey'):
            if p.get(k) is not None: p[k] = {n: self._in(v) for n, v in p[k].items()}
        out = getattr(self.meta.client, method)(**p)
        for k in ('Item', 'Attributes', 'LastEvaluatedKey'):
            if out.get(k) is not None: out[k] = self._item(out[k])
        if 'Items' in out: out['Items'] = [self._item(x) for x in out['Items']]
        return out

    def get_item(self, **p): return self._run('get_item', p)
    def put_item(self, **p): return self._run('put_item', p)
    def update_item(self, **p): return self._run('update_item', p)
    def delete_item(self, **p): return self._run('delete_item', p)
    def query(self, **p): return self._run('query', p)


class _Lambda(_Client):
    service = 'lambda'; models = {'Invoke': _model('Invoke')}

    @staticmethod
    def _error(r, data):
        try: j = json.loads(data)
        except ValueError: j = {}
        return dict(Error=dict(Code=(r.headers.get('x-amzn-ErrorType') or str(r.status)).split(':')[0], Message=j.get('Message') or j.get('message') or r.reason))

    def invoke(self, **p):
        if extra := set(p) - {'FunctionName', 'InvocationType', 'Payload', 'Qualifier'}: raise NotImplementedError('Invoke arguments: ' + ', '.join(sorted(extra)))
        body = p.get('Payload', b''); body = body.encode() if isinstance(body, str) else bytes(body); q = 'Qualifier=' + quote(str(p['Qualifier']), safe='-_.~') if p.get('Qualifier') else ''
        build = lambda p: ('POST', f'lambda.{self.region}.amazonaws.com', '/2015-03-31/functions/' + quote(p['FunctionName'], safe='') + '/invocations', q, {'X-Amz-Invocation-Type': p.get('InvocationType', 'RequestResponse'), 'Content-Length': str(len(body))}, body, hashlib.sha256(body).hexdigest())
        return self._call('Invoke', p, build, lambda r, d: dict(StatusCode=r.status, Payload=d, **({'FunctionError': r.headers['X-Amz-Function-Error']} if r.headers.get('X-Amz-Function-Error') else {})))


def client(service_name, region_name=None, config=None):
    kinds = {'s3': _S3, 'dynamodb': _DynamoDb, 'lambda': _Lambda}
    if service_name not in kinds: raise NotImplementedError(f'The worker package has no {service_name} client')
    return kinds[service_name](config, region_name)


def resource(service_name, region_name=None, config=None):
    if service_name != 'dynamodb': raise NotImplementedError(f'The worker package has no {service_name} resource')
    c = client('dynamodb', region_name, config); return SimpleNamespace(meta=SimpleNamespace(client=c), Table=lambda name: _Table(name, c))
