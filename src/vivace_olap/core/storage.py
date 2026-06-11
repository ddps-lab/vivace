"""Storage helpers for local filesystem and S3-backed cold data access."""

from __future__ import annotations

import os
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
from typing import Iterable

DEFAULT_VIVACE_OLAP_DATA_MODE = "local"
DEFAULT_VIVACE_OLAP_S3_BUCKET = "vivace-spotlake-data"


def get_vivace_olap_data_mode() -> str:
    mode = os.environ.get("VIVACE_OLAP_DATA_MODE", DEFAULT_VIVACE_OLAP_DATA_MODE).strip().lower()
    if mode not in {"local", "s3"}:
        raise ValueError(
            f"Unsupported VIVACE_OLAP_DATA_MODE '{mode}'. Expected one of: local, s3."
        )
    return mode


def get_vivace_olap_s3_bucket() -> str:
    return os.environ.get("VIVACE_OLAP_S3_BUCKET", DEFAULT_VIVACE_OLAP_S3_BUCKET).strip()


def is_s3_uri(path: str) -> bool:
    return path.startswith("s3://")


def join_data_path(root: str, name: str) -> str:
    clean_root = root.rstrip("/")
    return f"{clean_root}/{name}" if is_s3_uri(clean_root) else os.path.join(clean_root, name)


def split_s3_uri(uri: str) -> tuple[str, str]:
    if not is_s3_uri(uri):
        raise ValueError(f"Not an S3 URI: {uri}")
    remainder = uri[len("s3://") :]
    bucket, _, key = remainder.partition("/")
    if not bucket:
        raise ValueError(f"Invalid S3 URI: {uri}")
    return bucket, key


def _normalize_prefix(prefix: str) -> str:
    return prefix.rstrip("/")


@lru_cache(maxsize=1)
def _s3_client():
    import boto3

    return boto3.client("s3")


def _s3_path_exists(uri: str) -> bool:
    from botocore.exceptions import ClientError

    bucket, key = split_s3_uri(uri)
    if not key:
        response = _s3_client().list_objects_v2(Bucket=bucket, Prefix="", MaxKeys=1)
        return "Contents" in response
    try:
        _s3_client().head_object(Bucket=bucket, Key=key)
        return True
    except ClientError as exc:
        if exc.response["Error"]["Code"] in {"404", "NoSuchKey", "NotFound"}:
            return False
        raise


def path_exists(path: str) -> bool:
    if is_s3_uri(path):
        return _s3_path_exists(path)
    return os.path.exists(path)


def path_is_file(path: str) -> bool:
    if is_s3_uri(path):
        return _s3_path_exists(path)
    return os.path.isfile(path)


def path_getsize(path: str) -> int:
    if is_s3_uri(path):
        bucket, key = split_s3_uri(path)
        response = _s3_client().head_object(Bucket=bucket, Key=key)
        return int(response["ContentLength"])
    return os.path.getsize(path)


def path_read_text(path: str, *, encoding: str = "utf-8") -> str:
    if is_s3_uri(path):
        bucket, key = split_s3_uri(path)
        response = _s3_client().get_object(Bucket=bucket, Key=key)
        body = response["Body"].read()
        return body.decode(encoding)
    with open(path, "r", encoding=encoding) as handle:
        return handle.read()


def path_write_text(path: str, text: str, *, encoding: str = "utf-8") -> None:
    if is_s3_uri(path):
        bucket, key = split_s3_uri(path)
        _s3_client().put_object(Bucket=bucket, Key=key, Body=text.encode(encoding))
        return
    parent = os.path.dirname(path)
    if parent:
        os.makedirs(parent, exist_ok=True)
    with open(path, "w", encoding=encoding) as handle:
        handle.write(text)


def list_directory_entries(path: str) -> list[str]:
    if not is_s3_uri(path):
        return os.listdir(path)

    bucket, prefix = split_s3_uri(path)
    normalized_prefix = _normalize_prefix(prefix)
    list_prefix = f"{normalized_prefix}/" if normalized_prefix else ""
    paginator = _s3_client().get_paginator("list_objects_v2")

    entries: set[str] = set()
    for page in paginator.paginate(Bucket=bucket, Prefix=list_prefix):
        for item in page.get("Contents", []):
            key = item["Key"]
            if key == list_prefix:
                continue
            suffix = key[len(list_prefix) :] if list_prefix else key
            if not suffix or "/" in suffix:
                continue
            entries.add(suffix)
    return sorted(entries)


def list_child_prefixes(path: str) -> list[str]:
    """Return immediate child directory/prefix names under a local or S3 root."""
    if not is_s3_uri(path):
        return sorted(
            entry
            for entry in os.listdir(path)
            if os.path.isdir(os.path.join(path, entry))
        )

    bucket, prefix = split_s3_uri(path)
    normalized_prefix = _normalize_prefix(prefix)
    list_prefix = f"{normalized_prefix}/" if normalized_prefix else ""
    paginator = _s3_client().get_paginator("list_objects_v2")

    prefixes: set[str] = set()
    for page in paginator.paginate(Bucket=bucket, Prefix=list_prefix, Delimiter="/"):
        for item in page.get("CommonPrefixes", []):
            child = item.get("Prefix", "")
            suffix = child[len(list_prefix) :] if list_prefix else child
            suffix = suffix.rstrip("/")
            if suffix:
                prefixes.add(suffix)
    return sorted(prefixes)


def list_parquet_files(path: str, *, recursive: bool = False) -> list[str]:
    """List Parquet files under a local directory or S3 prefix."""
    if not is_s3_uri(path):
        if not os.path.isdir(path):
            return []
        files: list[str] = []
        if recursive:
            for root, _, names in os.walk(path):
                for name in names:
                    if name.endswith(".parquet"):
                        files.append(os.path.join(root, name))
        else:
            for name in os.listdir(path):
                full_path = os.path.join(path, name)
                if name.endswith(".parquet") and os.path.isfile(full_path):
                    files.append(full_path)
        return sorted(files)

    bucket, prefix = split_s3_uri(path)
    normalized_prefix = _normalize_prefix(prefix)
    list_prefix = f"{normalized_prefix}/" if normalized_prefix else ""
    paginator = _s3_client().get_paginator("list_objects_v2")

    files: list[str] = []
    for page in paginator.paginate(Bucket=bucket, Prefix=list_prefix):
        for item in page.get("Contents", []):
            key = item["Key"]
            if not key.endswith(".parquet"):
                continue
            suffix = key[len(list_prefix) :] if list_prefix else key
            if not recursive and "/" in suffix:
                continue
            files.append(f"s3://{bucket}/{key}")
    return sorted(files)


def filter_existing_paths(paths: Iterable[str]) -> list[str]:
    """Keep paths that exist, probing concurrently.

    Existence probes are one S3 HEAD each; serializing them puts a
    files-touched-proportional floor under every reader, so probe in parallel
    and preserve input order. boto3 clients are thread-safe to share once
    constructed (the cached ``_s3_client()``).
    """
    path_list = list(paths)
    if len(path_list) <= 1:
        return [path for path in path_list if path_exists(path)]
    if any(is_s3_uri(path) for path in path_list):
        _s3_client()  # construct once before the thread fan-out
    with ThreadPoolExecutor(max_workers=min(16, len(path_list))) as executor:
        existing = list(executor.map(path_exists, path_list))
    return [path for path, exists in zip(path_list, existing) if exists]
