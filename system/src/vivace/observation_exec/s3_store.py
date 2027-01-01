"""S3 implementation of the identical exact message object interface."""

from hashlib import sha256
from pathlib import PurePosixPath
from contextlib import contextmanager
from tempfile import TemporaryFile
from .codec import ObjectStore, compress_control, decompress_control
from .algebra import NotAdmitted
from vivace.paths import valid_s3_prefix


def _attempts(response):
    """1 + botocore's RetryAttempts of a response (1 when the response carries none)."""
    metadata = response.get("ResponseMetadata") if isinstance(response, dict) else None
    return 1 + int((metadata or {}).get("RetryAttempts", 0))


_opened = {}                # directory bucket -> when this process last asked it for something ahead of a write


def open_ahead(store, *, after=15.):
    """Have a session and a connection to a directory bucket before a task writes to it.

    S3 Express One Zone signs requests with a session of its own, which takes a request to get; a task that first reads
    its sources gets it meanwhile. Nothing is done for another kind of bucket or for one that was used just now."""
    from threading import Thread
    from time import monotonic
    bucket, client = getattr(store, 'bucket', ''), getattr(store, 'client', None)
    if not bucket.endswith('--x-s3') or client is None or monotonic() - _opened.get(bucket, -after) < after:
        return None
    _opened[bucket] = monotonic()

    def ask():
        try:
            client.head_bucket(Bucket=bucket)
        except Exception:  # noqa: BLE001 - the write reports its own error
            _opened.pop(bucket, None)
    thread = Thread(target=ask, daemon=True)
    thread.start()
    return thread


class S3ObjectStore(ObjectStore):
    """Read and write S3 objects for one invocation while recording request counts and timings."""

    def __init__(self, bucket, prefix, *, client, hedge=True):
        from .exchange_io import RequestLog
        if not valid_s3_prefix(prefix):
            raise NotAdmitted("S3_NAMESPACE", "Use a nonempty relative S3 prefix with safe path segments")
        self.bucket = bucket
        self.prefix = prefix
        self.client = client
        self.read_bytes = self.write_bytes = self.gets = self.puts = 0
        self.requests = RequestLog(hedge=hedge)

    def key(self, name):
        if not name:
            return self.prefix
        path = PurePosixPath(name)
        if path.is_absolute() or ".." in path.parts:
            raise NotAdmitted("OBJECT_KEY", name)
        return self.prefix + "/" + str(path)

    def uri(self, name):
        return f"s3://{self.bucket}/{self.key(name)}"

    def put(self, name, body):
        from .exchange_io import timed_request
        name, body = compress_control(name, body)
        key = self.key(name)

        def call():
            return None, _attempts(self.client.put_object(Bucket=self.bucket, Key=key, Body=body))
        timed_request(self.requests, "put", len(body), call)
        self.write_bytes += len(body)
        self.puts += 1
        return {"key": name, "bytes": len(body), "sha256": sha256(body).hexdigest()}

    def request_summary(self, since=0):
        return self.requests.summary(since)

    def _send_object(self, name, body):
        """Schedule a PUT on the part pool and return a future for its reference and elapsed time."""
        from time import perf_counter
        from .exchange_io import part_pool

        def send():
            began = perf_counter()
            return self.put(name, body), perf_counter() - began
        return part_pool().submit(send)

    def writer(self, name):
        """Open a streaming writer for the named object."""
        return S3ObjectWriter(self, name)

    def get(self, reference):
        if reference.get("segment") is not None:
            from .object_packs import read_segment
            return read_segment(self, reference)
        inline = self.inline_object(reference["key"])
        if inline is not None:
            from .object_packs import inline_bytes
            return decompress_control(reference["key"], inline_bytes(inline, reference))
        from .exchange_io import timed_request

        def call():
            response = self.client.get_object(Bucket=self.bucket, Key=self.key(reference["key"]))
            stream = response["Body"]
            try:
                return stream.read(), _attempts(response)
            finally:
                stream.close()
        body = timed_request(self.requests, "get", reference.get("bytes"), call)
        self.read_bytes += len(body)
        self.gets += 1
        if (
            len(body) != reference["bytes"]
            or sha256(body).hexdigest() != reference["sha256"]
        ):
            raise NotAdmitted("OBJECT_DIGEST", reference["key"])
        return decompress_control(reference["key"], body)

    @contextmanager
    def open_payload(self, reference):
        """Spool one verified object to local storage with a bounded transfer buffer."""
        if reference.get('segment') is not None:
            import io
            from .object_packs import read_segment
            yield io.BytesIO(read_segment(self, reference))
            return
        inline = self.inline_object(reference['key'])
        if inline is not None:
            import io
            from .object_packs import inline_bytes
            yield io.BytesIO(inline_bytes(inline, reference))
            return
        from time import perf_counter
        began = perf_counter()
        response = self.client.get_object(Bucket=self.bucket, Key=self.key(reference['key']))
        body = response['Body']
        with TemporaryFile() as handle:
            digest = sha256()
            size = 0
            try:
                while block := body.read(1024 * 1024):
                    digest.update(block)
                    size += len(block)
                    handle.write(block)
            finally:
                body.close()
            self.read_bytes += size
            self.gets += 1
            # A streamed payload is recorded, not hedged (its reader consumes it while it arrives).
            self.requests.record('get', perf_counter() - began, _attempts(response), size)
            if size != reference['bytes'] or digest.hexdigest() != reference['sha256']:
                raise NotAdmitted('OBJECT_DIGEST', reference['key'])
            handle.seek(0)
            yield handle


# Checksum fields an UploadPart response may carry; CompleteMultipartUpload
# repeats them per part when the upload has a checksum algorithm.
_PART_CHECKSUMS = ("ChecksumCRC32", "ChecksumCRC32C", "ChecksumCRC64NVME", "ChecksumSHA1", "ChecksumSHA256")


class S3ObjectWriter:
    """Stream one object to S3. Buffer bytes for parts and complete the upload only after all writes
    succeed."""

    def __init__(self, store, name):
        from .exchange_io import MULTIPART_MIN_BYTES, MULTIPART_PART_BYTES
        if name.endswith(".json"):
            raise NotAdmitted("OBJECT_STREAM", "Control documents are written whole")
        self.store, self.name, self.key = store, name, store.key(name)
        self.min_bytes, self.part_bytes = MULTIPART_MIN_BYTES, MULTIPART_PART_BYTES
        self.buffer = bytearray()
        self.digest = sha256()
        self.size = 0
        self.upload = None
        self.parts = []
        self.reference = None

    def __enter__(self):
        return self

    def __exit__(self, kind, error, trace):
        if self.reference is None:
            self.abort()
        return False

    def write(self, data):
        self.digest.update(data)
        self.size += len(data)
        self.buffer += data
        if self.upload is None and len(self.buffer) >= self.min_bytes:
            self._begin()
        if self.upload is not None:
            while len(self.buffer) >= self.part_bytes:
                self._send(bytes(self.buffer[:self.part_bytes]))
                del self.buffer[:self.part_bytes]
        return len(data)

    def _begin(self):
        from .exchange_io import part_pool, timed_request
        client, bucket, key, log = self.store.client, self.store.bucket, self.key, self.store.requests

        def create():
            def call():
                response = client.create_multipart_upload(Bucket=bucket, Key=key, ChecksumAlgorithm="CRC32")
                return response["UploadId"], _attempts(response)
            return timed_request(log, "multipart", 0, call, hedge=False)
        self.upload = part_pool().submit(create)

    def _send(self, chunk):
        from time import perf_counter
        from .exchange_io import part_pool, timed_request
        client, bucket, key, log = self.store.client, self.store.bucket, self.key, self.store.requests
        number, upload = len(self.parts) + 1, self.upload

        def send():
            upload_id = upload.result()
            began = perf_counter()

            def call():
                response = client.upload_part(Bucket=bucket, Key=key, UploadId=upload_id, PartNumber=number,
                                              Body=chunk, ChecksumAlgorithm="CRC32")
                part = {"ETag": response["ETag"], "PartNumber": number}
                part.update({k: response[k] for k in _PART_CHECKSUMS if response.get(k)})
                return part, _attempts(response)
            # (a directory bucket gives a part sent twice two entity tags, of which the last one counts)
            part = timed_request(log, "put", len(chunk), call, hedge=not bucket.endswith('--x-s3'))
            return part, perf_counter() - began
        self.parts.append(part_pool().submit(send))

    def close(self):
        """Finish the object; returns its reference {key, bytes, sha256}."""
        from time import perf_counter
        from .exchange_io import timed_request
        if self.reference is not None:
            return self.reference
        waited = perf_counter()
        client, bucket, key, log = self.store.client, self.store.bucket, self.key, self.store.requests
        if self.upload is None:
            body = bytes(self.buffer)

            def call():
                return None, _attempts(client.put_object(Bucket=bucket, Key=key, Body=body))
            timed_request(log, "put", len(body), call)
            parts, part_seconds = 1, 0.0
        else:
            if self.buffer or not self.parts:
                self._send(bytes(self.buffer))
            self.buffer = bytearray()
            sent = [future.result() for future in self.parts]
            upload_id = self.upload.result()
            listed = [part for part, _ in sent]

            def call():
                response = client.complete_multipart_upload(Bucket=bucket, Key=key, UploadId=upload_id,
                                                            MultipartUpload={"Parts": listed})
                return None, _attempts(response)
            timed_request(log, "multipart", 0, call, hedge=False)
            parts, part_seconds = len(listed), sum(seconds for _, seconds in sent)
        self.buffer = bytearray()
        self.store.write_bytes += self.size
        self.store.puts += 1
        self.reference = {"key": self.name, "bytes": self.size, "sha256": self.digest.hexdigest()}
        from .codec import note_write
        note_write(self.store, objects=1, multipart_objects=int(self.upload is not None), parts=parts,
                   bytes=self.size, put_wait_seconds=perf_counter() - waited, part_seconds_sum=part_seconds)
        return self.reference

    def abort(self):
        """Drop a started multipart upload (best effort); a single-PUT object was never sent."""
        self.buffer = bytearray()
        if self.upload is None or self.reference is not None:
            return
        try:
            for future in self.parts:
                future.exception()
            upload_id = self.upload.result()
            self.store.client.abort_multipart_upload(Bucket=self.store.bucket, Key=self.key, UploadId=upload_id)
        except Exception:  # noqa: BLE001 - the caller's error is the one to raise
            pass
