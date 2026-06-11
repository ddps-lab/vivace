"""Dataset bundle validation for the benchmark campaign."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from vivace_olap.campaign.spec import CampaignSpec
from vivace_olap.paths import REPO_ROOT


REQUIRED_BUNDLE_FILES = ("SOURCE.md", "build.py", "manifest.json")
REQUIRED_FORM_FIELDS = (
    "root",
    "s3_root",
    "files",
    "rows",
    "bytes",
    "content_hash_sha256",
    "atom_count",
    "shard_count",
    "A_row",
    "A_byte",
    "layout_manifest",
    "layout_manifest_sha256",
    "storage_manifest",
    "storage_manifest_sha256",
)
POSITIVE_NUMERIC_FORM_FIELDS = ("files", "rows", "bytes", "atom_count", "shard_count", "A_row", "A_byte")


@dataclass(frozen=True)
class BundleValidationIssue:
    dataset_id: str
    severity: str
    message: str

    def to_dict(self) -> dict[str, str]:
        return {
            "dataset_id": self.dataset_id,
            "severity": self.severity,
            "message": self.message,
        }


@dataclass(frozen=True)
class BundleValidationResult:
    bundle_count: int
    issues: tuple[BundleValidationIssue, ...]
    manifests: tuple[dict[str, Any], ...]

    @property
    def ok(self) -> bool:
        return not any(issue.severity == "error" for issue in self.issues)

    def to_dict(self) -> dict[str, Any]:
        return {
            "ok": self.ok,
            "bundle_count": self.bundle_count,
            "issues": [issue.to_dict() for issue in self.issues],
            "manifests": list(self.manifests),
        }


def _repo_path(path: str | Path) -> Path:
    raw = Path(path)
    return raw if raw.is_absolute() else REPO_ROOT / raw


def _load_json(path: Path) -> dict[str, Any]:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except Exception as exc:
        raise ValueError(f"{path}: invalid JSON: {exc}") from exc
    if not isinstance(payload, dict):
        raise ValueError(f"{path}: manifest must be a JSON object")
    return payload


def _looks_like_sha256(value: Any) -> bool:
    return isinstance(value, str) and len(value) == 64 and all(char in "0123456789abcdef" for char in value)


def _sha256_file(path: Path) -> str:
    import hashlib

    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _allowed_query_option_paths(dataset: Any) -> set[str]:
    paths: set[str] = set()
    if dataset.query_options_path:
        paths.add(str(dataset.query_options_path))
    extra_paths = dataset.extra.get("query_options_paths") if isinstance(dataset.extra, dict) else None
    if isinstance(extra_paths, dict):
        paths.update(str(path) for path in extra_paths.values() if path)
    return paths


def _validate_form_storage_manifest(
    *,
    dataset_id: str,
    form_id: str,
    form: Any,
) -> list[BundleValidationIssue]:
    issues: list[BundleValidationIssue] = []
    if not isinstance(form, dict):
        return [BundleValidationIssue(dataset_id, "error", f"manifest.forms.{form_id} must be an object")]

    for field in REQUIRED_FORM_FIELDS:
        if form.get(field) is None:
            issues.append(
                BundleValidationIssue(dataset_id, "error", f"manifest.forms.{form_id}.{field} is required")
            )

    for field in POSITIVE_NUMERIC_FORM_FIELDS:
        value = form.get(field)
        if value is None:
            continue
        try:
            numeric = float(value)
        except (TypeError, ValueError):
            issues.append(
                BundleValidationIssue(dataset_id, "error", f"manifest.forms.{form_id}.{field} must be numeric")
            )
            continue
        if numeric <= 0:
            issues.append(
                BundleValidationIssue(dataset_id, "error", f"manifest.forms.{form_id}.{field} must be positive")
            )

    for field in ("content_hash_sha256", "layout_manifest_sha256", "storage_manifest_sha256"):
        value = form.get(field)
        if value is not None and not _looks_like_sha256(value):
            issues.append(
                BundleValidationIssue(dataset_id, "error", f"manifest.forms.{form_id}.{field} must be sha256")
            )

    storage_manifest = form.get("storage_manifest")
    storage_hash = form.get("storage_manifest_sha256")
    if isinstance(storage_manifest, str) and storage_manifest:
        storage_path = _repo_path(storage_manifest)
        if not storage_path.exists():
            issues.append(
                BundleValidationIssue(
                    dataset_id,
                    "error",
                    f"manifest.forms.{form_id}.storage_manifest does not exist: {storage_manifest}",
                )
            )
        elif _looks_like_sha256(storage_hash) and _sha256_file(storage_path) != storage_hash:
            issues.append(
                BundleValidationIssue(
                    dataset_id,
                    "error",
                    f"manifest.forms.{form_id}.storage_manifest_sha256 does not match file",
                )
            )

    return issues


def validate_campaign_bundles(
    spec: CampaignSpec,
    *,
    require_complete: bool = False,
) -> BundleValidationResult:
    issues: list[BundleValidationIssue] = []
    manifests: list[dict[str, Any]] = []
    for dataset in spec.datasets:
        bundle_dir = _repo_path(dataset.bundle_path)
        if not bundle_dir.exists():
            issues.append(
                BundleValidationIssue(dataset.id, "error", f"missing bundle directory: {bundle_dir}")
            )
            continue
        for filename in REQUIRED_BUNDLE_FILES:
            path = bundle_dir / filename
            if not path.exists():
                issues.append(BundleValidationIssue(dataset.id, "error", f"missing {filename}"))

        manifest_path = bundle_dir / "manifest.json"
        if not manifest_path.exists():
            continue
        try:
            manifest = _load_json(manifest_path)
        except ValueError as exc:
            issues.append(BundleValidationIssue(dataset.id, "error", str(exc)))
            continue
        manifests.append(manifest)

        manifest_dataset_id = manifest.get("dataset_id")
        if manifest_dataset_id != dataset.id:
            issues.append(
                BundleValidationIssue(
                    dataset.id,
                    "error",
                    f"manifest dataset_id={manifest_dataset_id!r} does not match campaign dataset id",
                )
            )
        if manifest.get("schema_version") != 1:
            issues.append(BundleValidationIssue(dataset.id, "error", "manifest schema_version must be 1"))

        source = manifest.get("source")
        if not isinstance(source, dict) or not source.get("license") or not source.get("public_urls"):
            issues.append(
                BundleValidationIssue(dataset.id, "error", "manifest.source requires license and public_urls")
            )

        forms = manifest.get("forms")
        if not isinstance(forms, dict) or not {"scd2", "icp"}.issubset(forms):
            issues.append(BundleValidationIssue(dataset.id, "error", "manifest.forms must include scd2 and icp"))
        elif isinstance(forms, dict):
            for form_id in ("scd2", "icp"):
                issues.extend(
                    _validate_form_storage_manifest(
                        dataset_id=dataset.id,
                        form_id=form_id,
                        form=forms.get(form_id),
                    )
                )

        query_options = manifest.get("query_options")
        if not isinstance(query_options, dict) or not query_options.get("path"):
            issues.append(BundleValidationIssue(dataset.id, "error", "manifest.query_options.path is required"))
        elif str(query_options["path"]) not in _allowed_query_option_paths(dataset):
            explicit_routes = dataset.extra.get("query_options_paths") if isinstance(dataset.extra, dict) else None
            severity = "warning" if isinstance(explicit_routes, dict) and explicit_routes else "error"
            issues.append(
                BundleValidationIssue(
                    dataset.id,
                    severity,
                    "manifest.query_options.path differs from campaign query-options paths; using explicit campaign routing",
                )
            )

        window = manifest.get("window")
        if not isinstance(window, dict) or window.get("start") != dataset.window.start or window.get("end") != dataset.window.end:
            issues.append(
                BundleValidationIssue(dataset.id, "error", "manifest.window does not match the campaign config")
            )

        status = str(manifest.get("bundle_status", "unknown"))
        if status != "complete":
            severity = "error" if require_complete else "warning"
            issues.append(
                BundleValidationIssue(
                    dataset.id,
                    severity,
                    f"bundle_status={status}; bundle build/exactness artifacts are incomplete",
                )
            )
    return BundleValidationResult(
        bundle_count=len(manifests),
        issues=tuple(issues),
        manifests=tuple(manifests),
    )
