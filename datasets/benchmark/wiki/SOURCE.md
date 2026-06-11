# Wikipedia Revision Size Source

Dataset id: `wiki_enwiki_revision_size`

Source: Wikimedia MediaWiki History dumps for English Wikipedia revision events,
converted into page revision-size interval history.

Public inputs:

- MediaWiki History dump index:
  `https://dumps.wikimedia.org/other/mediawiki_history/`
- Local download manifests:
  `datasets/EXTERNAL_TEMPORAL_DATASETS/MEDIAWIKI_HISTORY/downloads/2026-03/`,
  `datasets/EXTERNAL_TEMPORAL_DATASETS/MEDIAWIKI_HISTORY/downloads/2026-04/`,
  `datasets/EXTERNAL_TEMPORAL_DATASETS/MEDIAWIKI_HISTORY/downloads/2026-05/`

License and redistribution:

- The MediaWiki History analytics dataset is released under the Creative
  Commons CC0 public domain dedication
  (https://dumps.wikimedia.org/other/mediawiki_history/readme.html), so the
  derived forms can be redistributed without restriction.
- Raw TSV/BZ2 dumps and generated Parquet forms are large regenerable artifacts
  and are kept out of git.

Target campaign window:

- `2026-03-01T00:00:00Z` to `2026-06-01T00:00:00Z`
- Local campaign forms:
  `datasets/EXTERNAL_TEMPORAL_DATASETS/MEDIAWIKI_HISTORY/derived/revision_size/forms_enwiki_202603_202605_month/`
- S3 campaign forms:
  `s3://vivace-spotlake-data/experiments/external_temporal_datasets/mediawiki_history/revision_size/forms_enwiki_202603_202605_month/`

Build notes:

- `datasets/benchmark/wiki/build.py` creates the campaign-bounded SCD2
  partitions and month ICP files from the staging roots above; the data
  package ships the results.
