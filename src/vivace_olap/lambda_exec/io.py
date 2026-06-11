"""S3/local exchange and final-result helpers for OLAP Lambda execution."""

from __future__ import annotations

import base64
import hashlib
import io
import json
from functools import lru_cache
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

import boto3
import polars as pl

from vivace_olap.lambda_exec.protocol import ExchangeRef, FinalResultRef, OlapQueryRequest


@lru_cache(maxsize=1)
def _s3_client():
    """Process-cached S3 client.

    Exchange writes fan out across a ThreadPoolExecutor; creating a client per
    call repeats session/credential resolution and concurrent creation from the
    default boto3 session is not thread-safe. boto3 clients are safe to share
    across threads once constructed.
    """
    return boto3.client("s3")


def serialize_dataframe(df: pl.DataFrame) -> bytes:
    buffer = io.BytesIO()
    df.write_parquet(buffer, compression="zstd")
    return buffer.getvalue()


def deserialize_dataframe(payload: bytes) -> pl.DataFrame:
    return pl.read_parquet(io.BytesIO(payload))


def schema_hash(df: pl.DataFrame) -> str:
    schema_payload = json.dumps({name: str(dtype) for name, dtype in df.schema.items()}, sort_keys=True)
    return hashlib.sha256(schema_payload.encode("utf-8")).hexdigest()[:16]


def deterministic_exchange_key(
    request: OlapQueryRequest,
    *,
    task_id: str,
    query_name: str,
    attempt: int | None = None,
) -> str:
    if attempt is None and request.task is not None:
        attempt = request.task.attempt
    attempt_part = f"attempt-{int(attempt or 0):03d}"
    return f"{request.exchange_prefix.rstrip('/')}/{request.query_id}/exchange/{task_id}/{attempt_part}/{query_name}.parquet"


def deterministic_final_key(request: OlapQueryRequest, *, query_name: str) -> str:
    return f"{request.exchange_prefix.rstrip('/')}/{request.query_id}/final/{query_name}.parquet"


def _local_exchange_path(request: OlapQueryRequest, key: str) -> Path:
    base = Path(request.local_exchange_dir or ".")
    return base / key


def _put_payload(request: OlapQueryRequest, *, key: str, payload: bytes) -> str:
    if request.exchange_bucket:
        _s3_client().put_object(Bucket=request.exchange_bucket, Key=key, Body=payload)
        return f"s3://{request.exchange_bucket}/{key}"
    path = _local_exchange_path(request, key)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists() and path.read_bytes() == payload:
        return str(path)
    path.write_bytes(payload)
    return str(path)


def _read_uri(uri: str) -> bytes:
    parsed = urlparse(uri)
    if parsed.scheme == "s3":
        obj = _s3_client().get_object(Bucket=parsed.netloc, Key=parsed.path.lstrip("/"))
        return obj["Body"].read()
    return Path(uri).read_bytes()


def read_json_uri(uri: str) -> Any:
    return json.loads(_read_uri(uri).decode("utf-8"))


def write_exchange_dataframe(
    df: pl.DataFrame,
    request: OlapQueryRequest,
    *,
    task_id: str,
    query_name: str,
    attempt: int | None = None,
) -> ExchangeRef:
    payload = serialize_dataframe(df)
    if attempt is None and request.task is not None:
        attempt = request.task.attempt
    attempt = int(attempt or 0)
    key = deterministic_exchange_key(request, task_id=task_id, query_name=query_name, attempt=attempt)
    uri = _put_payload(request, key=key, payload=payload)
    return ExchangeRef(
        uri=uri,
        rows=df.height,
        bytes=len(payload),
        schema_hash=schema_hash(df),
        query_name=query_name,
        task_id=task_id,
        attempt=attempt,
    )


def read_exchange_dataframe(ref: ExchangeRef | dict[str, Any]) -> pl.DataFrame:
    exchange_ref = ref if isinstance(ref, ExchangeRef) else ExchangeRef.from_dict(ref)
    return deserialize_dataframe(_read_uri(exchange_ref.uri))


def write_final_dataframe(
    df: pl.DataFrame,
    request: OlapQueryRequest,
    *,
    query_name: str,
) -> FinalResultRef:
    payload = serialize_dataframe(df)
    key = deterministic_final_key(request, query_name=query_name)
    uri = _put_payload(request, key=key, payload=payload)
    s3_uri = uri if uri.startswith("s3://") else f"local://{key}"
    return FinalResultRef(
        s3_uri=s3_uri,
        local_uri=None if uri.startswith("s3://") else uri,
        rows=df.height,
        bytes=len(payload),
        schema_hash=schema_hash(df),
    )


def read_final_dataframe(ref: FinalResultRef | dict[str, Any]) -> pl.DataFrame:
    final_ref = ref if isinstance(ref, FinalResultRef) else FinalResultRef.from_dict(ref)
    if final_ref.format == "manifest":
        manifest_uri = final_ref.local_uri or final_ref.s3_uri
        if manifest_uri.startswith("local://"):
            manifest_uri = manifest_uri[len("local://"):]
        manifest = read_json_uri(manifest_uri)
        frames = [read_exchange_dataframe(shard) for shard in manifest.get("shards", [])]
        if not frames:
            return pl.DataFrame()
        return pl.concat(frames, how="diagonal_relaxed")
    if final_ref.local_uri:
        return deserialize_dataframe(Path(final_ref.local_uri).read_bytes())
    return deserialize_dataframe(_read_uri(final_ref.s3_uri))


def dataframe_to_transport(
    df: pl.DataFrame,
    request: OlapQueryRequest,
    *,
    query_name: str,
) -> dict[str, Any]:
    """Compatibility transport used by older local runners.

    New coordinator paths use final_results, but tests and legacy workers still
    need inline/local/s3 result objects.
    """
    payload = serialize_dataframe(df)
    encoded = base64.b64encode(payload).decode("ascii")
    inline_size = len(encoded.encode("ascii"))
    base = {
        "format": "parquet",
        "rows": df.height,
        "serialized_bytes": len(payload),
        "bytes": len(payload),
        "schema_hash": schema_hash(df),
        "inline_payload_bytes": inline_size,
    }
    if inline_size <= request.inline_payload_limit_bytes:
        return {**base, "transport": "inline", "inline_payload": encoded}
    if request.return_mode == "inline":
        raise ValueError(
            f"Query result '{query_name}' exceeds Lambda synchronous payload limit "
            f"({inline_size} bytes > {request.inline_payload_limit_bytes} bytes)."
        )
    ref = write_exchange_dataframe(df, request, task_id=request.chunk_id, query_name=query_name)
    if ref.uri.startswith("s3://"):
        parsed = urlparse(ref.uri)
        return {**base, "transport": "s3", "s3_bucket": parsed.netloc, "s3_key": parsed.path.lstrip("/"), "exchange_ref": ref.to_dict()}
    return {**base, "transport": "local", "local_path": ref.uri, "exchange_ref": ref.to_dict()}


def load_transport_dataframe(result: dict[str, Any]) -> pl.DataFrame:
    transport = result.get("transport")
    if transport == "inline":
        payload = base64.b64decode(result["inline_payload"].encode("ascii"))
        return deserialize_dataframe(payload)
    if transport == "local":
        return pl.read_parquet(result["local_path"])
    if transport == "s3":
        obj = _s3_client().get_object(Bucket=result["s3_bucket"], Key=result["s3_key"])
        return deserialize_dataframe(obj["Body"].read())
    if "uri" in result:
        return read_exchange_dataframe(result)
    raise ValueError(f"Unsupported transport '{transport}'")
