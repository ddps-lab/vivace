# Third-party notices

The Vivace code in this repository is licensed under the MIT License (see
`LICENSE`). The repository additionally bundles the third-party components
listed below; each component remains under its own license.

## Prebuilt AWS Lambda layers (`iac/layer*.zip`)

The layer archives bundle unmodified Python wheels so the Lambda functions
can be deployed without a build step. Full license texts ship inside each
archive under the packages' `*.dist-info/` directories.

| Archive | Package | License |
| --- | --- | --- |
| `layer.zip` | boto3, botocore, s3transfer | Apache-2.0 |
| `layer.zip` | python-dateutil | Apache-2.0 / BSD-3-Clause |
| `layer.zip` | requests | Apache-2.0 |
| `layer.zip` | urllib3, charset-normalizer, jmespath | MIT |
| `layer.zip` | structlog | MIT / Apache-2.0 |
| `layer.zip` | certifi | MPL-2.0 |
| `layer.zip` | idna | BSD-3-Clause |
| `layer_duckdb.zip` | duckdb | MIT |
| `layer_duckdb.zip` | adbc-driver-duckdb | Apache-2.0 |
| `layer_polars.zip` | polars | MIT |

## MobilityDB-TPCDS benchmark material

`experiments/external_temporal_datasets/mobilitydb_tpcds/mobilitydb_engine/`
contains load SQL generated from the official MobilityDB-TPCDS benchmark
(https://github.com/MobilityDB/MobilityDB-TPCDS) and SQL reformulations of
its six temporal-algebra queries. MobilityDB code is provided under The
PostgreSQL License and includes PostGIS portions under GPLv2-or-later; the
original notice is retained in the generated SQL headers
(`sql/mobdb_load_items.sql`). The benchmark documentation is CC BY-SA 3.0.

## Datasets

Evaluation datasets are not stored in this repository. Their sources and
licensing terms are documented in `docs/dataset_sources.md`.
