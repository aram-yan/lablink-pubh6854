# data/

Nothing in `raw/` or `processed/` is committed.

- `raw/d_labitems.csv.gz` and `raw/d_labitems_to_loinc.csv`: fetched with
  `lablink fetch` (public, see top-level README).
- `raw/Loinc_<version>.zip`: download yourself from https://loinc.org/downloads/
  after free registration. The LOINC licence does not allow redistribution,
  so the zip, `Loinc.csv`, and anything derived from them (the Parquet
  catalog, FAISS indexes) stay local. Record the LOINC version you used in
  `results/` run metadata so the report can cite it.
- `processed/`: outputs of `lablink build-catalog` and the retrieval index.
