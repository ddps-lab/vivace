"""File locations shared by the Vivace client and Lambda workers."""

import os
import re
from pathlib import Path

INPUT_ROOT = Path(os.environ.get("VIVACE_SHARED_COLD_ROOT") or "inputs").expanduser().resolve()

_S3_SEGMENT = re.compile(r"[A-Za-z0-9_.-]+")


def valid_s3_prefix(prefix):
    """Accept a nonempty relative key prefix composed of ordinary path segments."""
    return (
        isinstance(prefix, str)
        and 0 < len(prefix) < 1024
        and all(part not in {".", ".."} and _S3_SEGMENT.fullmatch(part) for part in prefix.split("/"))
    )
