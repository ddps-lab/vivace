"""Build role-specific source trees for the serverless OLAP Lambda runtime."""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
from pathlib import Path
from typing import Iterable


REPO_ROOT = Path(__file__).resolve().parents[3]
SRC_ROOT = REPO_ROOT / "src"
PACKAGE_ROOT = SRC_ROOT / "vivace_olap"
DEFAULT_OUTPUT_ROOT = REPO_ROOT / "build" / "serverless_olap"
ROLES = ("coordinator", "worker", "merge")

COMMON_FILES = (
    "vivace_olap/__init__.py",
    "vivace_olap/paths.py",
    "vivace_olap/carriers",
    "vivace_olap/core",
    "vivace_olap/ir",
    "vivace_olap/planner",
    "vivace_olap/lambda_exec/__init__.py",
    "vivace_olap/lambda_exec/basis_replay.py",
    "vivace_olap/lambda_exec/custom_logical_plan.py",
    "vivace_olap/lambda_exec/dag_async.py",
    "vivace_olap/lambda_exec/dag_runtime.py",
    "vivace_olap/lambda_exec/io.py",
    "vivace_olap/lambda_exec/lambada_like.py",
    "vivace_olap/lambda_exec/logical_plan.py",
    "vivace_olap/lambda_exec/merge_policy.py",
    "vivace_olap/lambda_exec/merge_handler.py",
    "vivace_olap/lambda_exec/observers.py",
    "vivace_olap/lambda_exec/planner.py",
    "vivace_olap/lambda_exec/protocol.py",
    "vivace_olap/lambda_exec/key_domain_gate.py",
    "vivace_olap/lambda_exec/replay_plan.py",
)

ROLE_FILES = {
    "coordinator": (
        "vivace_olap/baselines",
        "vivace_olap/lambda_exec/coordinator.py",
        "vivace_olap/lambda_exec/coordinator_handler.py",
        "vivace_olap/lambda_exec/engine.py",
        "vivace_olap/lambda_exec/merge.py",
        "vivace_olap/lambda_exec/replay.py",
        "vivace_olap/lambda_exec/worker_handler.py",
    ),
    "worker": (
        "vivace_olap/baselines",
        "vivace_olap/lambda_exec/engine.py",
        "vivace_olap/lambda_exec/merge.py",
        "vivace_olap/lambda_exec/replay.py",
        "vivace_olap/lambda_exec/worker_handler.py",
    ),
    "merge": (
        "vivace_olap/lambda_exec/merge.py",
    ),
}

EXCLUDED_DIR_NAMES = {"__pycache__", ".pytest_cache"}
EXCLUDED_SUFFIXES = {".pyc", ".pyo"}


def _iter_source_files(relative_entry: str) -> Iterable[Path]:
    source = SRC_ROOT / relative_entry
    if source.is_file():
        yield source
        return
    if not source.is_dir():
        raise FileNotFoundError(f"Package entry does not exist: {source}")
    for path in source.rglob("*.py"):
        if any(part in EXCLUDED_DIR_NAMES for part in path.parts):
            continue
        if path.suffix in EXCLUDED_SUFFIXES:
            continue
        yield path


def _copy_file(source: Path, destination_root: Path) -> None:
    relative = source.relative_to(SRC_ROOT)
    destination = destination_root / relative
    destination.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(source, destination)


def build_role_package(role: str, output_root: Path = DEFAULT_OUTPUT_ROOT) -> Path:
    """Build one role-specific package tree and return its root."""
    if role not in ROLES:
        raise ValueError(f"Unknown role '{role}'. Expected one of: {', '.join(ROLES)}")

    role_root = output_root / role
    if role_root.exists():
        shutil.rmtree(role_root)
    role_root.mkdir(parents=True, exist_ok=True)

    entries = (*COMMON_FILES, *ROLE_FILES[role])
    copied: set[Path] = set()
    for entry in entries:
        for source in _iter_source_files(entry):
            if source in copied:
                continue
            _copy_file(source, role_root)
            copied.add(source)
    return role_root


def package_hash(root: Path) -> str:
    """Return a stable content hash for a generated package tree."""
    digest = hashlib.sha256()
    for path in sorted(root.rglob("*")):
        if not path.is_file():
            continue
        relative = path.relative_to(root).as_posix()
        digest.update(relative.encode("utf-8"))
        digest.update(b"\0")
        digest.update(path.read_bytes())
        digest.update(b"\0")
    return digest.hexdigest()


def build_all_packages(output_root: Path = DEFAULT_OUTPUT_ROOT) -> dict[str, Path]:
    return {role: build_role_package(role, output_root) for role in ROLES}


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build serverless OLAP Lambda source packages")
    parser.add_argument("--role", choices=[*ROLES, "all"], default="all")
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument("--terraform-json", action="store_true", help="Emit a Terraform external-data JSON object")
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    output_root = args.output_root
    if not output_root.is_absolute():
        output_root = REPO_ROOT / output_root
    roles = ROLES if args.role == "all" else (args.role,)
    roots = {role: build_role_package(role, output_root) for role in roles}
    hashes = {role: package_hash(root) for role, root in roots.items()}

    payload = {
        "output_root": str(output_root),
        **{f"{role}_dir": str(root) for role, root in roots.items()},
        **{f"{role}_hash": digest for role, digest in hashes.items()},
        "combined_hash": hashlib.sha256("".join(hashes[role] for role in sorted(hashes)).encode("ascii")).hexdigest(),
    }
    if args.terraform_json:
        print(json.dumps(payload))
    else:
        print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
