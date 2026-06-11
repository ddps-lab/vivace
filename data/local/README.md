# Data package staging

Extract the data package archives (https://doi.org/10.5281/zenodo.20639800)
into this directory, then verify from here:

```bash
sha256sum -c ../manifests/checksums.sha256
```

CAISO and MobilityDB-TPCDS inputs are staged here from their public sources:

```bash
scripts/rebuild_caiso_inputs.sh
scripts/fetch_mobilitydb_tpcds.sh
```

See `docs/artifact_evaluation_guide.md` (Mode 2) for the download location and
`docs/dataset_sources.md` for what each archive contains.
