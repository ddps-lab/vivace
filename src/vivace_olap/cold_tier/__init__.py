"""Cold tier utilities — materialization of alternative cold-tier forms.

Currently:
- ``materialize_intervals``: build atom-closed INTERVAL or open INTERVAL parquet
  files from the existing CDC (CP + AP) cold tier, one per period.
- ``group_interval_duration``: pack atom-local duration-encoded INTERVAL files
  into larger Parquet objects while preserving one atom per row group.
"""
