"""Make PyArrow available in a Lambda process from the installed libraries or the packaged library
image."""

from hashlib import sha256
from pathlib import Path, PurePosixPath
from time import perf_counter
from threading import Lock
import io
import json
import os
import sys
import zipfile
from .algebra import NotAdmitted

_arrow_lock = Lock()


def _refresh_polars_arrow(pyarrow):
    # The pinned Polars keeps aliases to one lazy proxy in its conversion
    # modules. Refresh that object too when Arrow arrives after Polars import.
    dependencies = sys.modules.get("polars._dependencies")
    if dependencies is not None and not dependencies._PYARROW_AVAILABLE:
        proxy = dependencies.pyarrow
        if "_module_available" in vars(proxy):
            proxy._module_available = True
            proxy.__dict__.update(pyarrow.__dict__)
        dependencies.pyarrow = pyarrow
        dependencies._PYARROW_AVAILABLE = True


def ensure_arrow(client):
    # Cold parallel readers must finish one archive installation/import before
    # another reader observes its directory or loads its shared libraries.
    with _arrow_lock:
        return _ensure_arrow(client)


def _ensure_arrow(client):
    began = perf_counter()
    loaded = "pyarrow" in sys.modules
    try:
        import pyarrow

        _refresh_polars_arrow(pyarrow)
        if loaded:
            return {
                "native_dependency_seconds": 0,
                "native_dependency_bytes": 0,
                "pyarrow_version": pyarrow.__version__,
            }
        # Import PyArrow once in this process.
        return {
            "native_dependency_seconds": perf_counter() - began,
            "native_dependency_bytes": 0,
            "pyarrow_version": pyarrow.__version__,
            "native_dependency_source": "installed",
        }
    except ModuleNotFoundError:
        pass
    pinned = os.environ.get("OBSERVATION_ARROW_ARCHIVE", "")
    if not pinned:
        raise NotAdmitted(
            "DEPENDENCY_MISSING", "Arrow is neither installed nor pinned as an archive"
        )
    ref = json.loads(pinned)
    root = Path("/tmp") / ("vivace-arrow-" + ref["sha256"][:16])
    marker = root / "complete"
    size = 0
    if not marker.exists():
        body = client.get_object(Bucket=ref["bucket"], Key=ref["key"])["Body"]
        try:
            data = body.read()
        finally:
            body.close()
        if len(data) != ref["bytes"] or sha256(data).hexdigest() != ref["sha256"]:
            raise NotAdmitted(
                "DEPENDENCY_DIGEST", "Arrow archive differs from the pinned package"
            )
        size = len(data)
        with zipfile.ZipFile(io.BytesIO(data)) as archive:
            if any(
                PurePosixPath(i.filename).is_absolute()
                or ".." in PurePosixPath(i.filename).parts
                for i in archive.infolist()
            ):
                raise NotAdmitted("DEPENDENCY_PATH", "Invalid pinned archive path")
            archive.extractall(root)
        marker.write_text(ref["sha256"])
    sys.path.insert(0, str(root / "python"))
    import pyarrow
    _refresh_polars_arrow(pyarrow)

    return {
        "native_dependency_seconds": perf_counter() - began,
        "native_dependency_bytes": size,
        "pyarrow_version": pyarrow.__version__,
        "native_dependency_source": "archive",
    }
