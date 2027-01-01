"""Make the separate 10,240 MiB component-study worker from a local worker kit."""

import argparse
import hashlib
import json
import shutil
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SHIM_SHA256 = "b9619dc8f7d8f6407a8b6d0b162fb85697a0a9a5636c9abd26bccf622a1a8a33"


def make(kit):
    base = kit / "worker.zip"
    target = kit / "control-worker.zip"
    if target.exists():
        raise FileExistsError(target)
    shim = (ROOT / "control/shim.py").read_bytes()
    if hashlib.sha256(shim).hexdigest() != SHIM_SHA256:
        raise ValueError("Changed comparison kernel")
    manifest = json.loads((ROOT / "worker-inputs.json").read_bytes())
    with zipfile.ZipFile(base) as z:
        names = set(z.namelist())
        if "shim.py" in names or z.testzip() is not None or len(names) != len(z.infolist()):
            raise ValueError("Use a fresh worker from build.sh")
        for path, digest in manifest["sources"].items():
            if hashlib.sha256(z.read(path)).hexdigest() != digest:
                raise ValueError(path)
    with base.open("rb") as src, target.open("xb") as out:
        shutil.copyfileobj(src, out)
    entry = zipfile.ZipInfo("shim.py", (2026, 1, 1, 0, 0, 0))
    entry.external_attr = 0o644 << 16
    entry.compress_type = zipfile.ZIP_DEFLATED
    with zipfile.ZipFile(target, "a") as z:
        z.writestr(entry, shim)
    with zipfile.ZipFile(target) as z:
        if z.testzip() is not None or set(z.namelist()) != names | {"shim.py"}:
            raise ValueError("Control package mismatch")
    return target


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("kit", type=Path)
    target = make(p.parse_args().kit)
    print(hashlib.sha256(target.read_bytes()).hexdigest(), target.name)
    print("Component study only · handler shim.handler")
