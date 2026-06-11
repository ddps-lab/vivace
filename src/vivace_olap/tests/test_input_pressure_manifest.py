from __future__ import annotations

import tempfile
import unittest
from datetime import datetime, timezone
from pathlib import Path

import polars as pl

from vivace_olap.cold_tier.input_pressure_manifest import (
    generate_scd2_input_pressure_manifest,
    input_pressure_manifest_staleness,
    load_input_pressure_manifest,
    manifest_path,
    write_input_pressure_manifest,
)
from vivace_olap.core.config import DatasetSpec
from vivace_olap.lambda_exec.planner import _apply_scd2_input_pressure_manifest
from vivace_olap.lambda_exec.protocol import BoundarySummary, OlapQueryRequest
from vivace_olap.planner.pressure import pressure_table_from_manifest


def _dt(value: str) -> datetime:
    return datetime.fromisoformat(value).replace(tzinfo=timezone.utc)


def _write_parquet(path: Path, rows: list[dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    pl.DataFrame(rows).write_parquet(path)


def _spec(root: Path) -> DatasetSpec:
    return DatasetSpec(
        id="unit_scd2_pressure",
        name="unit_scd2_pressure",
        dedup_data_path=str(root),
        raw_data_path=str(root),
        raw_file_prefix="",
        pk_columns=("entity_id",),
        time_column="From",
        instance_type_column="entity_id",
        region_column="entity_id",
        interval_stable_columns=("value",),
    )


def _seed_scd2_root(root: Path) -> None:
    # source_month=2025-03: entity1 lives Mar-May, entity2 lives Mar only.
    _write_parquet(
        root / "source_month=2025-03" / "data.parquet",
        [
            {"entity_id": 1, "From": _dt("2025-03-01T00:00:00"), "To": _dt("2025-06-01T00:00:00"), "value": 1.0},
            {"entity_id": 2, "From": _dt("2025-03-01T00:00:00"), "To": _dt("2025-03-20T00:00:00"), "value": 2.0},
        ],
    )
    # source_month=2025-04: entity3 lives Apr only.
    _write_parquet(
        root / "source_month=2025-04" / "data.parquet",
        [
            {"entity_id": 3, "From": _dt("2025-04-05T00:00:00"), "To": _dt("2025-04-25T00:00:00"), "value": 3.0},
        ],
    )


class InputPressureManifestTests(unittest.TestCase):
    def test_generate_records_overlap_and_growing_scan_per_atom(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _seed_scd2_root(root)
            manifest = generate_scd2_input_pressure_manifest(_spec(root))

        self.assertEqual(manifest["form"], "scd2")
        self.assertEqual(manifest["row_width_bytes"], 128)
        atoms = {atom["ap_period"]: atom for atom in manifest["atom_pressure"]}
        self.assertEqual(set(atoms), {"2025-03", "2025-04"})
        # Active overlap is bounded per month.
        self.assertEqual(atoms["2025-03"]["active_overlap_rows"], 2)  # entity1, entity2
        self.assertEqual(atoms["2025-04"]["active_overlap_rows"], 2)  # entity1 (carry), entity3
        # Scan grows as the April atom must also read the March source partition.
        self.assertGreater(atoms["2025-04"]["scan_bytes"], atoms["2025-03"]["scan_bytes"])
        self.assertEqual(atoms["2025-04"]["source_months"], ["2025-03", "2025-04"])

    def test_write_and_load_round_trip(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _seed_scd2_root(root)
            manifest = generate_scd2_input_pressure_manifest(_spec(root))
            written = write_input_pressure_manifest(str(root), manifest)
            self.assertEqual(written, str(manifest_path(str(root))))
            loaded = load_input_pressure_manifest(str(root))

        self.assertEqual(loaded, manifest)

    def test_pressure_table_uses_overlap_basis_not_scan(self) -> None:
        # The key guarantee: with a manifest, SCD2 basis equals the
        # active overlap rows, decoupled from the (large) compressed scan.
        scan_bytes = 400 * 1024 * 1024
        overlap_rows = 50_000
        manifest_pressure = {
            "enabled": True,
            "input_form": "scd2",
            "row_width_bytes": 128,
            "boundary_bytes": [
                {"start": "2025-03-01", "end": "2025-04-01", "ap_period": "2025-03", "bytes": scan_bytes},
            ],
            "max_boundary_bytes": scan_bytes,
            "total_bytes": scan_bytes,
            "boundary_basis_rows": [
                {"start": "2025-03-01", "end": "2025-04-01", "ap_period": "2025-03", "active_overlap_rows": overlap_rows},
            ],
        }
        boundaries = [BoundarySummary(start="2025-03-01", end="2025-04-01", ap_period="2025-03")]
        request = OlapQueryRequest(start="2025-03-01", end="2025-04-01", dataset="aws", queries=("q1",))

        table = pressure_table_from_manifest(request, boundaries, manifest_pressure)
        atom = table.atoms[0]

        self.assertEqual(atom.estimated_basis_rows, overlap_rows)
        # Scan-derived row estimate (cp_rows) is much larger and is NOT the basis.
        self.assertEqual(atom.cp_rows, scan_bytes // 128)
        self.assertNotEqual(atom.estimated_basis_rows, atom.cp_rows)
        self.assertLess(atom.estimated_basis_rows, atom.cp_rows)

    def test_pressure_table_falls_back_to_scan_basis_without_manifest(self) -> None:
        # ICP/CDC behavior preserved: no boundary_basis_rows -> basis = scan rows.
        scan_bytes = 256 * 1024 * 1024
        manifest_pressure = {
            "enabled": True,
            "boundary_bytes": [
                {"start": "2025-03-01", "end": "2025-04-01", "ap_period": "2025-03", "bytes": scan_bytes},
            ],
            "max_boundary_bytes": scan_bytes,
            "total_bytes": scan_bytes,
        }
        boundaries = [BoundarySummary(start="2025-03-01", end="2025-04-01", ap_period="2025-03")]
        request = OlapQueryRequest(start="2025-03-01", end="2025-04-01", dataset="aws", queries=("q1",))

        table = pressure_table_from_manifest(request, boundaries, manifest_pressure)
        atom = table.atoms[0]

        self.assertEqual(atom.estimated_basis_rows, scan_bytes // 128)
        self.assertEqual(atom.estimated_basis_rows, atom.cp_rows)

    def test_staleness_detects_new_source_month(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _seed_scd2_root(root)
            manifest = generate_scd2_input_pressure_manifest(_spec(root))

            fresh, reason = input_pressure_manifest_staleness(manifest, str(root))
            self.assertFalse(fresh, reason)

            _write_parquet(
                root / "source_month=2025-05" / "data.parquet",
                [{"entity_id": 4, "From": _dt("2025-05-02T00:00:00"), "To": _dt("2025-05-20T00:00:00"), "value": 4.0}],
            )
            stale, reason = input_pressure_manifest_staleness(manifest, str(root))

        self.assertTrue(stale)
        self.assertIn("2025-05", reason)

    def test_apply_manifest_preflight_errors_without_manifest(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            request = OlapQueryRequest(
                start="2025-03-01",
                end="2025-04-01",
                dataset="mobilitydb_tpcds_sf1",
                cold_root_override=tmp,
                cold_tier_form="scd2",
                queries=("q1",),
            )
            with self.assertRaises(ValueError) as ctx:
                _apply_scd2_input_pressure_manifest(request, {"enabled": True})
        self.assertIn("input-pressure manifest", str(ctx.exception))

    def test_apply_manifest_allows_missing_when_opted_out(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            request = OlapQueryRequest(
                start="2025-03-01",
                end="2025-04-01",
                dataset="mobilitydb_tpcds_sf1",
                cold_root_override=tmp,
                cold_tier_form="scd2",
                queries=("q1",),
                query_options={"planner_allow_missing_input_pressure_manifest": True},
            )
            merged = _apply_scd2_input_pressure_manifest(request, {"enabled": True})
        self.assertEqual(merged["pressure_basis"], "scd2_source_prefix_files_no_manifest")

    def test_apply_manifest_merges_overlap_basis(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _seed_scd2_root(root)
            manifest = generate_scd2_input_pressure_manifest(_spec(root))
            write_input_pressure_manifest(str(root), manifest)
            request = OlapQueryRequest(
                start="2025-03-01",
                end="2025-05-01",
                dataset="mobilitydb_tpcds_sf1",
                cold_root_override=str(root),
                cold_tier_form="scd2",
                queries=("q1",),
            )
            merged = _apply_scd2_input_pressure_manifest(request, {"enabled": True})

        self.assertEqual(merged["pressure_basis"], "scd2_overlap_manifest")
        self.assertEqual(merged["row_width_bytes"], 128)
        periods = {entry["ap_period"]: entry["active_overlap_rows"] for entry in merged["boundary_basis_rows"]}
        self.assertEqual(periods["2025-03"], 2)
        self.assertEqual(periods["2025-04"], 2)


if __name__ == "__main__":
    unittest.main()
