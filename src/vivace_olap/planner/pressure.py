"""Pressure estimates used by the root serverless OLAP planner.

The estimates in this module are deliberately small and stable.  Study
modules under ``serverless_lab`` may use richer experiment-specific models,
but runtime planning needs a compact schema that can appear in artifacts.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable

from vivace_olap.core.config import resolve_dataset_spec_with_override
from vivace_olap.core.file_utils import (
    get_cp_only_carry_in_files,
    get_in_range_anchor_files,
    get_required_file_groups,
)
from vivace_olap.core.storage import path_exists, path_getsize
from vivace_olap.lambda_exec.protocol import BoundarySummary, OlapQueryRequest


DEFAULT_ESTIMATED_ROW_WIDTH_BYTES = 128
DEFAULT_SERIALIZED_CARRIER_COMPRESSION_RATIO = 1 / 512


@dataclass(frozen=True)
class APAtomPressure:
    start: str
    end: str
    ap_period: str
    cp_bytes: int
    ap_bytes: int
    cp_rows: int
    ap_rows: int
    estimated_basis_rows: int
    estimated_carrier_rows: int
    estimated_carrier_bytes: int

    @property
    def total_bytes(self) -> int:
        return self.cp_bytes + self.ap_bytes

    def to_dict(self) -> dict[str, Any]:
        return {
            "start": self.start,
            "end": self.end,
            "ap_period": self.ap_period,
            "cp_bytes": self.cp_bytes,
            "ap_bytes": self.ap_bytes,
            "total_bytes": self.total_bytes,
            "cp_rows": self.cp_rows,
            "ap_rows": self.ap_rows,
            "estimated_basis_rows": self.estimated_basis_rows,
            "estimated_carrier_rows": self.estimated_carrier_rows,
            "estimated_carrier_bytes": self.estimated_carrier_bytes,
        }


@dataclass(frozen=True)
class PressureTable:
    query_family: str
    row_width_bytes: int
    atoms: tuple[APAtomPressure, ...]

    @property
    def atom_count(self) -> int:
        return len(self.atoms)

    @property
    def total_bytes(self) -> int:
        return sum(atom.total_bytes for atom in self.atoms)

    @property
    def max_atom_bytes(self) -> int:
        return max((atom.total_bytes for atom in self.atoms), default=0)

    @property
    def total_estimated_carrier_bytes(self) -> int:
        return sum(atom.estimated_carrier_bytes for atom in self.atoms)

    @property
    def max_estimated_carrier_bytes(self) -> int:
        return max((atom.estimated_carrier_bytes for atom in self.atoms), default=0)

    @property
    def total_estimated_basis_rows(self) -> int:
        return sum(atom.estimated_basis_rows for atom in self.atoms)

    def to_dict(self) -> dict[str, Any]:
        return {
            "query_family": self.query_family,
            "row_width_bytes": self.row_width_bytes,
            "atom_count": self.atom_count,
            "total_bytes": self.total_bytes,
            "max_atom_bytes": self.max_atom_bytes,
            "total_estimated_basis_rows": self.total_estimated_basis_rows,
            "total_estimated_carrier_bytes": self.total_estimated_carrier_bytes,
            "max_estimated_carrier_bytes": self.max_estimated_carrier_bytes,
            "atoms": [atom.to_dict() for atom in self.atoms],
        }


def query_family_for_request(request: OlapQueryRequest) -> str:
    if request.logical_plan is not None:
        return "custom_logical_plan"
    if len(request.queries) == 1:
        return request.queries[0]
    return "mixed_named_queries"


def carrier_row_factor(query_family: str) -> float:
    if query_family == "q4":
        return 2.0
    if query_family == "q2":
        return 0.25
    if query_family in {"q1", "q3_i", "q3_d", "q3_u"}:
        return 1.0
    if query_family == "custom_logical_plan":
        return 1.5
    return 2.0


def carrier_width_bytes(query_family: str) -> int:
    if query_family == "q2":
        return 96
    if query_family == "q4":
        return 64
    if query_family == "custom_logical_plan":
        return 128
    return 160


def serialized_carrier_bytes(carrier_rows: int, *, query_family: str) -> int:
    raw_bytes = carrier_rows * carrier_width_bytes(query_family)
    if raw_bytes <= 0:
        return 0
    return max(1, int(raw_bytes * DEFAULT_SERIALIZED_CARRIER_COMPRESSION_RATIO))


def _safe_path_size(path: str, *, path_size: Callable[[str], int] | None = None) -> int:
    try:
        if path_size is not None:
            return int(path_size(path))
        return path_getsize(path) if path_exists(path) else 0
    except Exception:
        return 0


def _estimate_rows(size_bytes: int, *, row_width_bytes: int) -> int:
    if size_bytes <= 0:
        return 0
    return max(1, size_bytes // max(1, row_width_bytes))


def build_ap_atom_pressure_table(
    request: OlapQueryRequest,
    boundaries: list[BoundarySummary],
    *,
    path_size: Callable[[str], int] | None = None,
    row_width_bytes: int = DEFAULT_ESTIMATED_ROW_WIDTH_BYTES,
) -> PressureTable:
    dataset_spec = resolve_dataset_spec_with_override(
        request.dataset,
        dedup_data_path=request.cold_root_override,
    )
    query_family = query_family_for_request(request)
    atoms: list[APAtomPressure] = []
    for boundary in boundaries:
        anchor_file, carry_in_cps, in_range_cps = get_required_file_groups(
            boundary.start,
            boundary.end,
            dataset_spec.dedup_data_path,
        )
        in_range_aps = (
            get_in_range_anchor_files(boundary.start, boundary.end, dataset_spec.dedup_data_path)
            if request.use_anchor_points
            else []
        )
        carry_files = (
            [anchor_file]
            if request.use_anchor_points
            else get_cp_only_carry_in_files(boundary.start, dataset_spec.dedup_data_path)
        )
        ap_bytes = sum(_safe_path_size(path, path_size=path_size) for path in [*carry_files, *in_range_aps])
        cp_bytes = sum(_safe_path_size(path, path_size=path_size) for path in [*carry_in_cps, *in_range_cps])
        cp_rows = _estimate_rows(cp_bytes, row_width_bytes=row_width_bytes)
        ap_rows = _estimate_rows(ap_bytes, row_width_bytes=row_width_bytes)
        basis_rows = cp_rows + ap_rows
        carrier_rows = int(max(1, basis_rows * carrier_row_factor(query_family))) if basis_rows else 0
        atoms.append(
            APAtomPressure(
                start=boundary.start,
                end=boundary.end,
                ap_period=boundary.ap_period,
                cp_bytes=cp_bytes,
                ap_bytes=ap_bytes,
                cp_rows=cp_rows,
                ap_rows=ap_rows,
                estimated_basis_rows=basis_rows,
                estimated_carrier_rows=carrier_rows,
                estimated_carrier_bytes=serialized_carrier_bytes(carrier_rows, query_family=query_family),
            )
        )
    return PressureTable(query_family=query_family, row_width_bytes=row_width_bytes, atoms=tuple(atoms))


def pressure_table_from_manifest(
    request: OlapQueryRequest,
    boundaries: list[BoundarySummary],
    manifest_pressure: dict[str, Any],
    *,
    row_width_bytes: int = DEFAULT_ESTIMATED_ROW_WIDTH_BYTES,
) -> PressureTable:
    query_family = query_family_for_request(request)
    manifest_row_width = int(manifest_pressure.get("row_width_bytes") or 0) or row_width_bytes
    by_key = {
        (str(entry.get("start")), str(entry.get("end")), str(entry.get("ap_period"))): int(entry.get("bytes", 0) or 0)
        for entry in manifest_pressure.get("boundary_bytes") or []
        if isinstance(entry, dict)
    }
    # Materialized basis (active overlap rows) supplied by an offline input-pressure
    # manifest (e.g. SCD2 vivace_input_pressure.json). When present it decouples the
    # worker's materialized basis from the compressed scan, so peak memory is sized on
    # the rows a worker actually holds after overlap instead of the full scan.
    basis_entries: list[tuple[str, str, str, int]] = []
    for entry in manifest_pressure.get("boundary_basis_rows") or []:
        if not isinstance(entry, dict):
            continue
        rows = int(entry.get("active_overlap_rows", entry.get("basis_rows", 0)) or 0)
        basis_entries.append(
            (str(entry.get("start")), str(entry.get("end")), str(entry.get("ap_period")), rows)
        )
    basis_by_key = {(start, end, ap): rows for (start, end, ap, rows) in basis_entries}
    basis_by_period = {ap: rows for (start, end, ap, rows) in basis_entries}

    def _manifest_basis_rows(boundary: BoundarySummary) -> int | None:
        # Exact monthly atoms match by key/period. A boundary spanning several
        # manifest atoms (single full atom or a pressure group) sums the overlap
        # of every manifest atom intersecting it, a conservative (OOM-safe) bound.
        if (boundary.start, boundary.end, boundary.ap_period) in basis_by_key:
            return basis_by_key[(boundary.start, boundary.end, boundary.ap_period)]
        if boundary.ap_period in basis_by_period:
            return basis_by_period[boundary.ap_period]
        if not basis_entries:
            return None
        window_start = boundary.start[:10]
        window_end = boundary.end[:10]
        overlapped = [
            rows
            for (start, end, _ap, rows) in basis_entries
            if start[:10] < window_end and end[:10] > window_start
        ]
        return sum(overlapped) if overlapped else None

    fallback_total = int(manifest_pressure.get("total_bytes", 0) or 0)
    fallback_max = int(manifest_pressure.get("max_boundary_bytes", 0) or 0)
    fallback_per_boundary = fallback_total // max(1, len(boundaries)) if fallback_total else fallback_max
    atoms: list[APAtomPressure] = []
    for boundary in boundaries:
        total = by_key.get((boundary.start, boundary.end, boundary.ap_period), fallback_per_boundary)
        cp_bytes = total
        ap_bytes = 0
        cp_rows = _estimate_rows(cp_bytes, row_width_bytes=manifest_row_width)
        manifest_basis = _manifest_basis_rows(boundary)
        if manifest_basis is not None:
            basis_rows = max(0, manifest_basis)
        else:
            # ICP/CDC: no materialized manifest, so the basis equals the scan row
            # estimate (atom-local interval decode, no build step).
            basis_rows = cp_rows
        carrier_rows = int(max(1, basis_rows * carrier_row_factor(query_family))) if basis_rows else 0
        atoms.append(
            APAtomPressure(
                start=boundary.start,
                end=boundary.end,
                ap_period=boundary.ap_period,
                cp_bytes=cp_bytes,
                ap_bytes=ap_bytes,
                cp_rows=cp_rows,
                ap_rows=0,
                estimated_basis_rows=basis_rows,
                estimated_carrier_rows=carrier_rows,
                estimated_carrier_bytes=serialized_carrier_bytes(carrier_rows, query_family=query_family),
            )
        )
    return PressureTable(query_family=query_family, row_width_bytes=manifest_row_width, atoms=tuple(atoms))
