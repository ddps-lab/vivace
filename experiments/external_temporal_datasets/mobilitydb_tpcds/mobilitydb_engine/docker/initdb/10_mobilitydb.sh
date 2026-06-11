#!/bin/bash
# Overrides the stock image init (its 10_postgis.sh does CREATE EXTENSION
# postgis against a DB that already has it -> fatal duplicate-key on boot).
# CREATE EXTENSION mobilitydb CASCADE pulls in postgis only if missing.
set -e
psql -v ON_ERROR_STOP=1 --username "${POSTGRES_USER:-postgres}" --dbname "${POSTGRES_DB:-postgres}" \
  -c "CREATE EXTENSION IF NOT EXISTS mobilitydb CASCADE;"
