"""References to intermediate results exchanged by Vivace workers."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class ExchangeRef:
    uri: str
    rows: int
    bytes: int
    schema_hash: str
    format: str = "parquet"
    query_name: str | None = None
    task_id: str | None = None
    attempt: int | None = None
    # Small objects travel in the commit as base64, with the URI as their identifier.
    inline: str | None = None

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> "ExchangeRef":
        return cls(
            uri=str(payload["uri"]),
            rows=int(payload.get("rows", 0)),
            bytes=int(payload.get("bytes", payload.get("serialized_bytes", 0))),
            schema_hash=str(payload.get("schema_hash", "unknown")),
            format=str(payload.get("format", "parquet")),
            query_name=payload.get("query_name"),
            task_id=payload.get("task_id"),
            attempt=int(payload["attempt"]) if payload.get("attempt") is not None else None,
            inline=str(payload["inline"]) if payload.get("inline") is not None else None,
        )

    def to_dict(self) -> dict[str, Any]:
        payload = {
            "uri": self.uri,
            "rows": self.rows,
            "bytes": self.bytes,
            "schema_hash": self.schema_hash,
            "format": self.format,
        }
        if self.query_name is not None:
            payload["query_name"] = self.query_name
        if self.task_id is not None:
            payload["task_id"] = self.task_id
        if self.attempt is not None:
            payload["attempt"] = self.attempt
        if self.inline is not None:
            payload["inline"] = self.inline
        return payload
