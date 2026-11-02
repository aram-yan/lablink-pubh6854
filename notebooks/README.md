# notebooks/

Analysis notebooks (pandas, matplotlib). Rules:

- Commit with outputs cleared (Kernel > Restart & Clear Output) so diffs stay
  readable.
- Every number or figure a notebook produces is also written to `results/`
  as a file (`.tsv`, `.json`, `.png`); the report cites those files, not the
  notebook.
- Read inputs from `results/` and `annotations/` by relative path from the
  repo root, so `jupyter lab` started in the repo root just works.

Run with the project env:

```bash
conda activate lablink
conda install jupyterlab matplotlib   # once, if not already present
jupyter lab
```

Planned: `review_threshold.ipynb` (issue #3), `error_categories_by_stage.ipynb`
(issue #4).
