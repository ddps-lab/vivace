"""Make the bundled implementation importable and keep study scripts offline."""

import os
import sys
from pathlib import Path

BASE = Path(__file__).resolve().parents[1]
PACKAGE = BASE / "src" / "vivace"


def install():
    if not __debug__:
        raise RuntimeError("Run engine checks without -O so template assertions are enabled.")
    sys.dont_write_bytecode = True
    sys.path[:0] = [str(BASE), str(BASE / "src"), str(PACKAGE), str(BASE.parent)]
    os.environ["AWS_EC2_METADATA_DISABLED"] = "true"
    os.environ["AWS_CONFIG_FILE"] = os.devnull
    os.environ["AWS_SHARED_CREDENTIALS_FILE"] = os.devnull
    os.environ["PYTEST_DISABLE_PLUGIN_AUTOLOAD"] = "1"
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
    os.environ.setdefault("POLARS_MAX_THREADS", "3")

    def audit(event, args):
        if event in {"socket.connect", "socket.getaddrinfo", "socket.connect_ex", "socket.sendto"}:
            raise RuntimeError("This experiment runs offline.")

    sys.addaudithook(audit)
