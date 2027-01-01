#!/bin/sh
# The host compiles Python. Only the worker ZIP receives the ARM64 binaries.
set -eu
if [ "$#" -ne 1 ]; then
    echo "Usage: $0 NEW_OUTPUT_DIRECTORY" >&2
    exit 2
fi
base=$(CDPATH= cd "$(dirname "$0")" && pwd)
exec uv run --no-project --python 3.13 --with 'zstandard==0.25.0' python -B "$base/build.py" --out "$1"
