"""Build the Vivace Lambda worker and its companion libraries locally."""

import argparse
import hashlib
import json
import os
import platform
import shutil
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path

import frames

HERE = Path(__file__).resolve().parent


def sha(b):
    return hashlib.sha256(b).hexdigest()


def checked(body, expected, member):
    if sha(body) != expected:
        raise ValueError(f"Unexpected digest for {member}. Check the release and tool versions.")
    return body


def trusted_roots(cert):
    wanted = (
        b'# Label: "Amazon Root CA ',
        b'# Label: "Starfield Root Certificate Authority - G2"',
        b'# Label: "Starfield Services Root Certificate Authority - G2"',
    )
    roots = [x for x in cert.strip().split(b"\n\n") if any(label in x for label in wanted)]
    if len(roots) != 6:
        raise ValueError("Expected the six worker trust anchors")
    return b"\n\n".join(roots) + b"\n"


def strip(src, dest):
    dest.parent.mkdir(parents=True, exist_ok=True)
    tool = os.environ.get("ARM64_STRIP")
    if not tool:
        native = platform.system() == "Linux" and platform.machine() == "aarch64"
        tool = shutil.which("strip" if native else "aarch64-linux-gnu-strip") or shutil.which("llvm-strip")
    if tool:
        subprocess.run([tool, "--strip-unneeded", "-o", dest, src], check=True)
    else:
        # The pinned Linux wheels are usable unchanged on the Lambda worker.
        shutil.copyfile(src, dest)


def selected(root, paths, dest):
    for rel in paths:
        src = (root / rel).resolve()
        if not src.is_relative_to(root.resolve()) or not src.is_file():
            raise ValueError(f"Missing input {rel}")
        target = dest / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(src, target)


def build(wheels, dest, work):
    inputs = json.loads((HERE / "worker-inputs.json").read_bytes())
    for rel, expected in inputs["bootstrap"].items():
        checked((HERE / rel).read_bytes(), expected, rel)
    sources = inputs["sources"]
    for rel, expected in sources.items():
        checked((HERE.parent / "src" / rel).read_bytes(), expected, rel)
    # Graph certification hashes every top-level runtime source on both ends.
    runtime = "vivace/observation_exec/"
    expected = {runtime + path.name for path in (HERE.parent / "src" / runtime).glob("*.py")}
    if not expected or {name for name in sources if name.startswith(runtime)} != expected:
        raise ValueError("Client and worker must use the same runtime sources")
    py = work / "python"
    task = work / "worker"
    native = work / "native"
    selected(HERE.parent / "src", sources, task)
    selected(wheels, inputs["dependencies"], py)
    for rel in inputs["libraries"]:
        strip(wheels / rel, native / rel)
    (backend,) = (wheels / "zstandard").glob("backend_c.cpython-313-aarch64-*.so")
    strip(backend, work / "backend_c.so")

    def trace(name):
        return json.loads((HERE / "trace" / (name + ".json")).read_bytes())

    code, index = frames.code_bundle(
        [(HERE / "aws", ()), (py, ()), (task, ())], trace("order"), trace("order")["early"]
    )
    hot, libs, copy = frames.library_bundle(native, trace("pages"))
    files = {
        "boot.py": (HERE / "boot.py").read_bytes(),
        "code.bin": code,
        "code.idx": index,
        "hot.bin": hot,
        "libs.idx": libs,
        "backend_c.so": (work / "backend_c.so").read_bytes(),
        "boto3/aws_roots.pem": trusted_roots((wheels / "botocore/cacert.pem").read_bytes()),
    }
    files.update({name: (task / name).read_bytes() for name in sources})
    package = work / "worker.zip"
    with zipfile.ZipFile(package, "w") as archive:
        for n, body in sorted(files.items()):
            z = zipfile.ZipInfo(n, (2026, 1, 1, 0, 0, 0))
            z.external_attr = 0o644 << 16
            z.compress_type = zipfile.ZIP_STORED if n.endswith(".bin") else zipfile.ZIP_DEFLATED
            archive.writestr(z, body)
    with zipfile.ZipFile(package) as archive:
        if archive.testzip() or set(archive.namelist()) != files.keys():
            raise ValueError("Worker ZIP verification failed")
    (work / "libraries.bin").write_bytes(copy)
    digests = {n: sha((work / n).read_bytes()) for n in ("worker.zip", "libraries.bin")}
    dest.mkdir(parents=True, exist_ok=True)
    for n in (*digests, "SHA256SUMS"):
        if (dest / n).exists():
            raise FileExistsError(dest / n)
    for n, h in digests.items():
        shutil.copyfile(work / n, dest / n)
        print(f"{n}  {(dest / n).stat().st_size / 2**20:.1f} MiB")
    (dest / "SHA256SUMS").write_text("".join(f"{h}  {n}\n" for n, h in digests.items()))


if __name__ == "__main__":
    if sys.version_info[:2] != (3, 13):
        raise SystemExit("Use CPython 3.13 to produce the Lambda bytecode.")
    if os.environ.get("PYTHONHASHSEED") != "0":
        os.execve(
            sys.executable, [sys.executable, "-B", *sys.argv], dict(os.environ, PYTHONHASHSEED="0")
        )
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--wheels", type=Path, help="Use an existing verified wheel directory")
    cli.add_argument("--out", type=Path, required=True)
    args = cli.parse_args()
    with tempfile.TemporaryDirectory(prefix="vivace-kit-") as d:
        if args.wheels is None:
            args.wheels = Path(d) / "wheels"
            subprocess.run(
                [
                    "uv",
                    "pip",
                    "install",
                    "--target",
                    args.wheels,
                    "--no-deps",
                    "--require-hashes",
                    "--only-binary",
                    ":all:",
                    "--python-version",
                    "3.13",
                    "--python-platform",
                    "aarch64-manylinux_2_28",
                    "-r",
                    HERE / "arm64.lock",
                ],
                check=True,
            )
        build(args.wheels.resolve(), args.out.resolve(), Path(d))
