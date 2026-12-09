"""Command-line entry point: `lablink <command>`."""
from __future__ import annotations

import json
import time
from pathlib import Path

import click
import pandas as pd

from lablink import data

RECALL_CUTOFFS = (1, 5, 20, 50)  # reported by retrieve / rerank when <= k


def _load_items_and_queries(data_dir: Path):
    """d_labitems, the gold table, the positional gold Series and the query texts."""
    from lablink import normalize

    items = data.load_labitems(data_dir / "raw" / "d_labitems.csv.gz")
    gold_table = data.load_gold(data_dir / "raw" / "d_labitems_to_loinc.csv")
    gold = data.gold_series(items, gold_table)
    queries = [
        normalize.build_query(r.label, r.fluid, r.category)
        for r in items[["label", "fluid", "category"]].itertuples(index=False)
    ]
    return items, gold_table, gold, queries


def _recall_metrics(candidates: pd.DataFrame, gold: pd.Series) -> dict[str, float]:
    """recall@k for each cutoff the candidate table can support, plus its own depth.

    One gold code per item, so "gold in top-k" is recall@k; precision_at_k
    computes exactly that fraction and keeps its name for Isabel's harness.
    """
    from lablink import evaluate

    depth = int(candidates["rank"].max()) if len(candidates) else 0
    cutoffs = sorted({k for k in RECALL_CUTOFFS if k <= depth} | {depth})
    return {f"recall_at_{k}": evaluate.precision_at_k(candidates, gold, k) for k in cutoffs}


def _answer_metrics(candidates: pd.DataFrame, gold: pd.Series) -> dict[str, float]:
    """Abstention rate and precision when answering, over the scorable items of *gold*.

    An abstention is a rank-1 row whose code is adjudicate.ABSTAIN (an item
    without a rank-1 row counts as one too). A stage that always answers has
    abstention 0 and a precision equal to its recall@1.
    """
    from lablink.adjudicate import ABSTAIN

    scorable = gold.dropna()
    top1 = candidates[candidates["rank"].eq(1)].set_index("query_idx")["loinc"]
    top1 = top1.reindex(scorable.index)
    answered = top1.notna() & top1.ne(ABSTAIN)
    right = top1.eq(scorable)
    return {
        "abstention_rate": float(1 - answered.mean()),
        "precision_answered": float(right[answered].mean()) if answered.any() else float("nan"),
    }


@click.group()
@click.version_option(package_name="lablink")
def main() -> None:
    """LabLink: map free-text lab items to LOINC."""


@main.command()
@click.option(
    "--data-dir", type=click.Path(path_type=Path), default=Path("data"), show_default=True
)
def fetch(data_dir: Path) -> None:
    """Download the MIMIC demo lab table and the gold mapping into DATA_DIR/raw."""
    paths = data.fetch_all(data_dir / "raw")
    for k, p in paths.items():
        click.echo(f"{k}: {p}")


@main.command()
@click.option(
    "--data-dir", type=click.Path(path_type=Path), default=Path("data"), show_default=True
)
@click.option(
    "--out", type=click.Path(path_type=Path), default=None,
    help="write JSON here (default results/coverage.json)",
)
def coverage(data_dir: Path, out: Path | None) -> None:
    """Report how many demo items have a gold LOINC code (the scorable set)."""
    items = data.load_labitems(data_dir / "raw" / "d_labitems.csv.gz")
    gold = data.load_gold(data_dir / "raw" / "d_labitems_to_loinc.csv")
    cov = data.coverage(items, gold)
    out = out or Path("results") / "coverage.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(cov, indent=2) + "\n")
    click.echo(json.dumps(cov, indent=2))
    click.echo(f"wrote {out}")


@main.command()
@click.option(
    "--data-dir", type=click.Path(path_type=Path), default=Path("data"), show_default=True
)
@click.option(
    "--out", type=click.Path(path_type=Path),
    default=Path("tools/evaluation/split.json"), show_default=True,
)
@click.option("--test-fraction", type=float, default=None, help="held out share (default 0.3)")
@click.option("--seed", type=int, default=None, help="draw seed (default: 6854)")
def split(data_dir: Path, out: Path, test_fraction: float | None, seed: int | None) -> None:
    """Draw the fixed dev / test split of the scorable items (itemids only, committed).

    Stratified by fluid and category over the items that have a gold LOINC
    code. Rules, prompts and thresholds are developed on dev; test is for
    the final report. Rerunning with the defaults reproduces the same file.
    """
    from lablink import split as split_mod

    seed = split_mod.SPLIT_SEED if seed is None else seed
    test_fraction = split_mod.TEST_FRACTION if test_fraction is None else test_fraction
    items, _, gold, _ = _load_items_and_queries(data_dir)
    scorable = items.loc[gold.notna().to_numpy(), ["itemid", *split_mod.SPLIT_STRATA]]
    parts = split_mod.make_split(scorable, test_fraction=test_fraction, seed=seed)
    doc = {
        "seed": seed,
        "strata": list(split_mod.SPLIT_STRATA),
        "test_fraction": test_fraction,
        "source": "d_labitems.csv.gz items with a LOINC code in d_labitems_to_loinc.csv",
        "n_scorable": int(len(scorable)),
        "n_dev": len(parts["dev"]),
        "n_test": len(parts["test"]),
        **parts,
    }
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(doc, indent=2) + "\n", newline="\n")
    click.echo(split_mod.stratum_table(scorable, parts).to_string(index=False))
    click.echo(f"{len(scorable)} scorable items: {len(parts['dev'])} dev, "
               f"{len(parts['test'])} test -> {out}")


@main.command("build-catalog")
@click.option(
    "--loinc", "loinc_path", type=click.Path(exists=True, path_type=Path), required=True,
    help="LOINC release zip or Loinc.csv (download from loinc.org, never committed)",
)
@click.option(
    "--out", type=click.Path(path_type=Path),
    default=Path("data/processed/loinc_catalog.parquet"), show_default=True,
)
def build_catalog(loinc_path: Path, out: Path) -> None:
    """Build the lab-class LOINC catalog Parquet from the LOINC table."""
    from lablink import catalog

    table = catalog.read_loinc_table(loinc_path)
    cat = catalog.build_catalog(table)
    catalog.write_catalog(cat, out)
    click.echo(f"{len(table):,} LOINC rows -> {len(cat):,} active lab codes -> {out}")


@main.command()
@click.option(
    "--data-dir", type=click.Path(path_type=Path), default=Path("data"), show_default=True
)
@click.option(
    "--catalog", "catalog_path", type=click.Path(path_type=Path),
    default=Path("data/processed/loinc_catalog.parquet"), show_default=True,
)
@click.option(
    "--index", "index_path", type=click.Path(path_type=Path),
    default=Path("data/processed/retrieval.faiss"), show_default=True,
    help="FAISS index; reused when present unless --rebuild",
)
@click.option("--rebuild", is_flag=True, help="re-encode the catalog even if the index exists")
@click.option(
    "--out", type=click.Path(path_type=Path),
    default=Path("results/candidates_retrieval.parquet"), show_default=True,
)
@click.option(
    "--metrics", "metrics_path", type=click.Path(path_type=Path),
    default=Path("results/metrics_retrieval.json"), show_default=True,
)
@click.option("-k", "top_k", type=int, default=50, show_default=True, help="candidates per item")
@click.option("--model", default=None, help="sentence-transformers model (default: MiniLM-L6-v2)")
def retrieve(
    data_dir: Path, catalog_path: Path, index_path: Path, rebuild: bool,
    out: Path, metrics_path: Path, top_k: int, model: str | None,
) -> None:
    """Embed lab items, retrieve top-k LOINC candidates, score against the gold mapping."""
    from lablink import retrieve

    if not catalog_path.exists():
        raise click.ClickException(
            f"catalog not found at {catalog_path}. Build it first:\n"
            "  lablink build-catalog --loinc data/raw/Loinc_<version>.zip"
        )
    items, _, gold, queries = _load_items_and_queries(data_dir)
    catalog = pd.read_parquet(catalog_path)

    retriever = retrieve.Retriever(model or retrieve.DEFAULT_MODEL)
    how = retrieve.build_or_load(retriever, catalog, index_path, rebuild=rebuild)
    click.echo(f"index {how}: {retriever.index.ntotal:,} catalog vectors ({index_path})")
    candidates = retriever.search(queries, k=top_k)

    out.parent.mkdir(parents=True, exist_ok=True)
    candidates.to_parquet(out, index=False)
    metrics = {
        "stage": "retrieval",
        "model": retriever.model_name,
        "k": top_k,
        "n_catalog": int(len(catalog)),
        "n_queries": int(len(queries)),
        "n_scorable": int(gold.notna().sum()),
        **_recall_metrics(candidates, gold),
        "candidates": str(out),
    }
    metrics_path.parent.mkdir(parents=True, exist_ok=True)
    metrics_path.write_text(json.dumps(metrics, indent=2) + "\n")
    click.echo(json.dumps(metrics, indent=2))
    click.echo(f"wrote {out} and {metrics_path}")


@main.command()
@click.option(
    "--candidates", "candidates_path", type=click.Path(exists=True, path_type=Path),
    default=Path("results/candidates_retrieval.parquet"), show_default=True,
    help="dense candidates to fuse with; only read",
)
@click.option(
    "--data-dir", type=click.Path(path_type=Path), default=Path("data"), show_default=True
)
@click.option(
    "--catalog", "catalog_path", type=click.Path(exists=True, path_type=Path),
    default=Path("data/processed/loinc_catalog.parquet"), show_default=True,
)
@click.option(
    "--out", type=click.Path(path_type=Path),
    default=Path("results/candidates_hybrid.parquet"), show_default=True,
)
@click.option(
    "--metrics", "metrics_path", type=click.Path(path_type=Path),
    default=Path("results/metrics_hybrid.json"), show_default=True,
)
@click.option("-k", "top_k", type=int, default=50, show_default=True, help="candidates per item")
def hybrid(
    candidates_path: Path, data_dir: Path, catalog_path: Path, out: Path,
    metrics_path: Path, top_k: int,
) -> None:
    """Rank the catalog with BM25 and fuse that with the dense candidates by RRF."""
    from lablink import lexical

    _, _, gold, queries = _load_items_and_queries(data_dir)
    catalog = pd.read_parquet(catalog_path)
    dense = pd.read_parquet(candidates_path)
    if len(dense) and dense["query_idx"].max() >= len(queries):
        raise click.ClickException(
            f"{candidates_path} refers to a query_idx beyond the {len(queries)} queries"
        )

    start = time.perf_counter()
    index = lexical.BM25Index(catalog)
    fused = lexical.reciprocal_rank_fusion(dense, index.search(queries, k=top_k), k=top_k)
    seconds = time.perf_counter() - start

    out.parent.mkdir(parents=True, exist_ok=True)
    fused.to_parquet(out, index=False)
    metrics = {
        "stage": "hybrid",
        "model": lexical.MODEL_NAME,
        "input": str(candidates_path),
        "k": top_k,
        "n_catalog": int(len(catalog)),
        "n_queries": int(len(queries)),
        "n_scorable": int(gold.notna().sum()),
        "seconds": round(seconds, 1),
        **_recall_metrics(fused, gold),
        "candidates": str(out),
    }
    metrics_path.parent.mkdir(parents=True, exist_ok=True)
    metrics_path.write_text(json.dumps(metrics, indent=2) + "\n")
    click.echo(json.dumps(metrics, indent=2))
    click.echo(f"wrote {out} and {metrics_path}")


@main.command("rerank")
@click.option(
    "--candidates", "candidates_path", type=click.Path(exists=True, path_type=Path),
    default=Path("results/candidates_retrieval.parquet"), show_default=True,
)
@click.option(
    "--data-dir", type=click.Path(path_type=Path), default=Path("data"), show_default=True
)
@click.option(
    "--catalog", "catalog_path", type=click.Path(exists=True, path_type=Path),
    default=Path("data/processed/loinc_catalog.parquet"), show_default=True,
)
@click.option(
    "--out", type=click.Path(path_type=Path),
    default=Path("results/candidates_rerank.parquet"), show_default=True,
)
@click.option(
    "--metrics", "metrics_path", type=click.Path(path_type=Path),
    default=Path("results/metrics_rerank.json"), show_default=True,
)
@click.option(
    "--confidence", "confidence_path", type=click.Path(path_type=Path),
    default=Path("results/confidence_rerank.tsv"), show_default=True,
    help="per-item top1 - top2 margin with correctness, for choosing the review threshold",
)
@click.option("--batch-size", type=int, default=64, show_default=True)
@click.option("--model", default=None, help="cross-encoder model (default: ms-marco MiniLM-L-6)")
def rerank_cmd(
    candidates_path: Path, data_dir: Path, catalog_path: Path, out: Path,
    metrics_path: Path, confidence_path: Path, batch_size: int, model: str | None,
) -> None:
    """Re-score every retrieved candidate with a cross-encoder and re-rank per item."""
    from lablink import rerank

    items, _, gold, queries = _load_items_and_queries(data_dir)
    catalog = pd.read_parquet(catalog_path)
    candidates = pd.read_parquet(candidates_path)
    model_name = model or rerank.DEFAULT_MODEL
    click.echo(f"scoring {len(candidates):,} (query, candidate) pairs with {model_name}")

    start = time.perf_counter()
    reranked = rerank.rerank(
        candidates, queries, catalog, model_name=model_name, batch_size=batch_size, progress=True
    )
    seconds = time.perf_counter() - start

    out.parent.mkdir(parents=True, exist_ok=True)
    reranked.to_parquet(out, index=False)
    metrics = {
        "stage": "rerank",
        "model": model_name,
        "input": str(candidates_path),
        "k": int(reranked["rank"].max()) if len(reranked) else 0,
        "n_queries": int(len(queries)),
        "n_scorable": int(gold.notna().sum()),
        "n_pairs_scored": int(len(candidates)),
        "seconds": round(seconds, 1),
        **_recall_metrics(reranked, gold),
        "candidates": str(out),
    }
    metrics_path.parent.mkdir(parents=True, exist_ok=True)
    metrics_path.write_text(json.dumps(metrics, indent=2) + "\n")
    click.echo(json.dumps(metrics, indent=2))
    click.echo(f"wrote {out} and {metrics_path}")

    confidence = rerank.confidence_table(reranked, items, gold)
    confidence_path.parent.mkdir(parents=True, exist_ok=True)
    confidence.to_csv(confidence_path, sep="\t", index=False)
    scored = confidence[confidence["correct"].notna()]
    median_right = scored.loc[scored["correct"].eq(True), "margin"].median()
    median_wrong = scored.loc[scored["correct"].eq(False), "margin"].median()
    click.echo(
        f"margin (top1 - top2) median: correct {median_right:.3f}, wrong {median_wrong:.3f}"
    )
    click.echo(f"wrote {confidence_path}")


# first one found wins: the reranked hybrid candidates under either spelling, then plain hybrid
ADJUDICATE_INPUTS = (
    "candidates_hybrid_rerank.parquet", "candidates_rerank_hybrid.parquet",
    "candidates_hybrid.parquet",
)


def _llm_input(candidates_path: Path | None, out_dir: Path) -> Path:
    """The candidate table an LLM stage reads: the given one, or the default in OUT_DIR."""
    if candidates_path is None:
        found = [out_dir / name for name in ADJUDICATE_INPUTS if (out_dir / name).exists()]
        if not found:
            raise click.ClickException(
                f"no candidate table in {out_dir} (looked for {', '.join(ADJUDICATE_INPUTS)}); "
                "pass --candidates"
            )
        return found[0]
    if not candidates_path.exists():
        raise click.ClickException(f"no candidate table at {candidates_path}")
    return candidates_path


def _restrict_items(
    items: pd.DataFrame, gold: pd.Series, candidates: pd.DataFrame,
    split_path: Path | None, part: str | None, sample: int | None, seed: int,
) -> tuple[pd.DataFrame, pd.Series, list[int] | None]:
    """Keep one part of a split file and/or a random sample of scorable items.

    Returns (candidates, gold, sampled itemids or None), both tables cut to the kept items.
    """
    import numpy as np

    if (split_path is None) != (part is None):
        raise click.ClickException("--split and --part go together")
    if split_path is not None:
        split = json.loads(split_path.read_text())
        if not isinstance(split.get(part), list):
            raise click.ClickException(f"{split_path} has no itemid list called {part!r}")
        in_part = items.index[items["itemid"].isin(split[part])]
        candidates = candidates[candidates["query_idx"].isin(in_part)]
        gold = gold[gold.index.isin(in_part)]
    sampled_itemids = None
    if sample is not None:
        scorable = gold.dropna().index.to_numpy()
        picked = np.sort(
            np.random.default_rng(seed).choice(scorable, min(sample, len(scorable)), replace=False)
        )
        candidates = candidates[candidates["query_idx"].isin(picked)]
        sampled_itemids = [int(i) for i in items["itemid"].to_numpy()[picked]]
    return candidates, gold, sampled_itemids


def _loinc_release(release: Path | None, data_dir: Path) -> Path:
    """The LOINC release to read: the one given, else ./Loinc_*, else raw/Loinc_*.zip."""
    if release is not None:
        if not release.exists():
            raise click.ClickException(f"no LOINC release at {release}")
        return release
    found = sorted(p for p in Path(".").glob("Loinc_*") if p.is_dir())
    found += sorted((data_dir / "raw").glob("Loinc_*.zip"))
    if not found:
        raise click.ClickException("no LOINC release found; pass --release")
    return found[0]


@main.command("loinc-index")
@click.option("--release", type=click.Path(path_type=Path), default=None,
              help="extracted LOINC release folder or its zip (default: ./Loinc_* or "
              "DATA_DIR/raw/Loinc_*.zip)")
@click.option(
    "--data-dir", type=click.Path(path_type=Path), default=Path("data"), show_default=True
)
@click.option(
    "--out-dir", type=click.Path(path_type=Path), default=Path("results/loinc_families"),
    show_default=True,
)
@click.option("--curated/--no-curated", default=True,
              help="use the curated specimen rules (blood, plasma, body fluid)")
def loinc_index_cmd(release: Path | None, data_dir: Path, out_dir: Path, curated: bool) -> None:
    """One row per LOINC code: family keys, umbrellas, near-equivalents, representative.

    Reads only the LOINC release. Writes OUT_DIR/loinc_index.parquet and
    .tsv. They hold LOINC content: keep OUT_DIR git-ignored.
    """
    from lablink.loinc_index import LoincIndex

    release = _loinc_release(release, data_dir)
    start = time.perf_counter()
    click.echo(f"reading {release} ...")
    index = LoincIndex.from_release(release)
    table = index.table(curated=curated)
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = "loinc_index" if curated else "loinc_index_notation_only"
    table.to_parquet(out_dir / f"{stem}.parquet", index=False)
    table.to_csv(out_dir / f"{stem}.tsv", sep="\t", index=False)
    live = table[table["concept_key"].ne("")]
    click.echo(f"{len(table):,} codes ({len(live):,} live) -> {out_dir / stem}.parquet/.tsv "
               f"in {time.perf_counter() - start:.0f}s")
    click.echo(f"live codes with an umbrella: {int(live['n_umbrellas'].gt(0).sum()):,}; "
               f"representatives: {int(live['is_representative'].sum()):,} test concepts")


@main.command("loinc-browser")
@click.option("--release", type=click.Path(path_type=Path), default=None,
              help="extracted LOINC release folder or its zip (default: ./Loinc_* or "
              "DATA_DIR/raw/Loinc_*.zip)")
@click.option(
    "--data-dir", type=click.Path(path_type=Path), default=Path("data"), show_default=True
)
@click.option("--port", type=int, default=8766, show_default=True,
              help="port on 127.0.0.1 (the page shows LOINC content: localhost only)")
@click.option("--open/--no-open", "open_browser", default=True,
              help="open the page in the default browser")
def loinc_browser_cmd(release: Path | None, data_dir: Path, port: int,
                      open_browser: bool) -> None:
    """A local page to browse LOINC families: search a code, see its umbrellas,
    near-equivalents and test concept. Reads only the LOINC release. Ctrl-C stops it."""
    from lablink import loinc_browser
    from lablink.loinc_index import LoincIndex

    release = _loinc_release(release, data_dir)
    click.echo(f"reading {release} ...")
    index = LoincIndex.from_release(release)
    try:
        server = loinc_browser.make_server(index, str(release), port)
    except OSError as exc:
        raise click.ClickException(f"cannot listen on {loinc_browser.HOST}:{port}: {exc}") from exc
    url = f"http://{loinc_browser.HOST}:{server.server_address[1]}/"
    click.echo(f"LOINC families page: {url}  (Ctrl-C to stop)")
    if open_browser:
        import webbrowser

        webbrowser.open(url)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        click.echo("stopped")
    finally:
        server.server_close()


@main.command("family-prep")
@click.option(
    "--candidates", "candidates_path", type=click.Path(path_type=Path), default=None,
    help="candidate table to prepare (default: the one `lablink adjudicate` reads)",
)
@click.option(
    "--data-dir", type=click.Path(path_type=Path), default=Path("data"), show_default=True
)
@click.option(
    "--catalog", "catalog_path", type=click.Path(path_type=Path),
    default=Path("data/processed/loinc_catalog.parquet"), show_default=True,
)
@click.option("--release", type=click.Path(path_type=Path), default=None,
              help="LOINC release folder or zip (default: ./Loinc_* or DATA_DIR/raw/Loinc_*.zip)")
@click.option(
    "--split", "split_path", type=click.Path(exists=True, path_type=Path),
    default=Path("tools/evaluation/split.json"), show_default=True,
)
@click.option("--part", type=click.Choice(["dev", "test"]), default="dev", show_default=True,
              help="dev: preferences cross-fitted on dev, scored on dev. test: preferences "
              "learned on all of dev, nothing scored")
@click.option("--order/--no-order", default=True, show_default=True,
              help="put each concept's likeliest member in the concept's best slot")
@click.option("--specimen-rule/--no-specimen-rule", default=True, show_default=True,
              help="when ordering, rank first the specimen the label or fluid names, else "
              "blood, serum or plasma")
@click.option("--specimen-exceptions/--no-specimen-exceptions", default=True, show_default=True,
              help="with --specimen-rule: analytes LOINC usage measures mostly outside blood "
              "default to their usual specimen; split ones keep it close behind blood")
@click.option("--group/--no-group", default=False, show_default=True,
              help="keep each concept's codes together and add display text for the LLM")
@click.option("--top-n", type=int, default=20, show_default=True,
              help="codes kept per item when grouping (what the LLM is shown)")
@click.option("--folds", type=int, default=5, show_default=True)
@click.option(
    "--out-dir", type=click.Path(path_type=Path), default=Path("results"), show_default=True
)
@click.option("--run", "run_name", default=None,
              help="names OUT_DIR/candidates_<run>.parquet and metrics_<run>.json")
def family_prep_cmd(
    candidates_path: Path | None, data_dir: Path, catalog_path: Path, release: Path | None,
    split_path: Path, part: str, order: bool, specimen_rule: bool, specimen_exceptions: bool,
    group: bool, top_n: int, folds: int,
    out_dir: Path, run_name: str | None,
) -> None:
    """Prepare a candidate table with LOINC families: reorder within a test concept
    and/or group concepts for the LLM. Experimental; tune on dev only."""
    from lablink import family_retrieval as fr
    from lablink import split as split_mod

    release = _loinc_release(release, data_dir)
    candidates_path = _llm_input(candidates_path, out_dir)
    items, _, gold, _ = _load_items_and_queries(data_dir)
    parts_by = split_mod.gold_by_part(gold, items, split_mod.read_split(split_path))
    dev_gold, part_gold = parts_by["dev"], parts_by[part]
    candidates = pd.read_parquet(candidates_path)
    candidates = candidates[candidates["query_idx"].isin(part_gold.index)]
    parts = fr.read_parts(release)
    system_of = parts.set_index("loinc")["SYSTEM"].to_dict()
    concept_of = parts.set_index("loinc")["concept"].to_dict()
    groups = fr.item_groups(items)
    out = candidates
    if order:
        if part == "dev":
            item_prefs = fr.cross_fitted_prefs(dev_gold, groups, system_of, folds=folds)
            lookup = lambda q: fr.prefs_for(groups[q], item_prefs.get(q, {}))  # noqa: E731
        else:
            learned = fr.learn_specimen_prefs(dev_gold, groups, system_of)
            lookup = lambda q: fr.prefs_for(groups[q], learned)  # noqa: E731
        rule = None
        if specimen_rule:
            from lablink import specimen as sp

            label_of, fluid_of = items["label"].tolist(), items["fluid"].tolist()
            defaults = (sp.analyte_defaults(sp.usage_profile(parts))
                        if specimen_exceptions else None)
            rule = lambda q: sp.rule_prefs(label_of[q], fluid_of[q], defaults)  # noqa: E731
        out = fr.reorder_within_concepts(out, parts, lookup, rule=rule)
    if group:
        names = pd.read_parquet(catalog_path, columns=["loinc", "LONG_COMMON_NAME"]) \
            .set_index("loinc")["LONG_COMMON_NAME"].to_dict()
        out = fr.group_for_display(out, parts, names, top_n=top_n)
    run_name = run_name or "family_" + "_".join(
        [*(["order"] if order else []), *(["group"] if group else [])] or ["none"]) + f"_{part}"
    out_dir.mkdir(parents=True, exist_ok=True)
    table = out_dir / f"candidates_{run_name}.parquet"
    out.to_parquet(table, index=False)
    metrics = {"stage": "family_prep", "input": str(candidates_path), "release": str(release),
               "part": part, "order": order,
               "specimen_rule": specimen_rule if order else None,
               "specimen_exceptions": specimen_exceptions if order and specimen_rule else None,
               "group": group,
               "top_n": top_n if group else None,
               "folds": folds if order and part == "dev" else None,
               "n_items": int(out["query_idx"].nunique()), "candidates": str(table)}
    if part == "dev":  # the test part is scored once, in the final report, not here
        for name, tab in (("input", candidates), ("output", out)):
            for k in (1, 5, 20):
                metrics[f"{name}_recall_at_{k}"] = evaluate_recall(tab, part_gold, k)
                metrics[f"{name}_concept_recall_at_{k}"] = fr.concept_recall(
                    tab, part_gold, concept_of, k)
    metrics_path = out_dir / f"metrics_{run_name}.json"
    metrics_path.write_text(json.dumps(metrics, indent=2) + "\n")
    click.echo(json.dumps(metrics, indent=2))


def evaluate_recall(candidates: pd.DataFrame, gold: pd.Series, k: int) -> float:
    from lablink import evaluate

    return evaluate.precision_at_k(candidates, gold, k)


@main.command("learned-rerank")
@click.option(
    "--candidates", "candidates_path", type=click.Path(path_type=Path), default=None,
    help="a `lablink rerank` table (default: the reranked hybrid candidates in OUT_DIR)",
)
@click.option(
    "--index", "index_path", type=click.Path(path_type=Path),
    default=Path("results/loinc_families/loinc_index.parquet"), show_default=True,
    help="the `lablink loinc-index` table",
)
@click.option(
    "--data-dir", type=click.Path(path_type=Path), default=Path("data"), show_default=True
)
@click.option(
    "--split", "split_path", type=click.Path(exists=True, path_type=Path),
    default=Path("tools/evaluation/split.json"), show_default=True,
)
@click.option("--part", type=click.Choice(["dev", "test"]), default="dev", show_default=True,
              help="dev: each item ranked by a model trained on other folds, then scored. "
              "test: a model trained on all of dev ranks the test items; nothing is scored")
@click.option("--folds", type=int, default=5, show_default=True)
@click.option("--seed", type=int, default=6854, show_default=True)
@click.option(
    "--out-dir", type=click.Path(path_type=Path), default=Path("results"), show_default=True
)
@click.option("--run", "run_name", default="learned_rerank", show_default=True,
              help="writes OUT_DIR/candidates_<run>_<part>.parquet and metrics_<run>_<part>.json")
@click.option("--save-model", type=click.Path(path_type=Path), default=None,
              help="also save the model trained on all of dev (joblib)")
def learned_rerank_cmd(
    candidates_path: Path | None, index_path: Path, data_dir: Path, split_path: Path,
    part: str, folds: int, seed: int, out_dir: Path, run_name: str, save_model: Path | None,
) -> None:
    """Rerank candidates with a model that learns from the dev items' gold codes.

    Features: the cross-encoder's score and the retrieval ranks, plus each
    code's LOINC family (specimen preference, result-type cue, common test
    rank, umbrella position, label words). Training uses dev items only, with
    folds grouped by gold code and common test rank in coarse buckets, so no
    code is learned by heart. The model only reorders each list: it never
    adds a code. Experimental, kept out of the assignment for now.
    """
    from lablink import family_retrieval as fr
    from lablink import learned_rerank as lr
    from lablink import split as split_mod

    if not index_path.exists():
        raise click.ClickException(
            f"no LOINC family index at {index_path}; build it with `lablink loinc-index`")
    candidates_path = _llm_input(candidates_path, out_dir)
    start = time.perf_counter()
    items, _, gold, _ = _load_items_and_queries(data_dir)
    by_part = split_mod.gold_by_part(gold, items, split_mod.read_split(split_path))
    dev_gold = by_part["dev"].dropna()
    targets = by_part[part].dropna().index
    candidates = pd.read_parquet(candidates_path)
    labels = dict(enumerate(items["label"].tolist()))
    groups = fr.item_groups(items)
    table = pd.read_parquet(index_path).set_index("LOINC_NUM")
    system_of = table["SYSTEM"].fillna("").to_dict()

    # every dev item gets specimen preferences learned without its own gold
    fold_of = lr.grouped_folds(dev_gold, folds=folds, seed=seed)
    dev_prefs = lr.prefs_by_fold(dev_gold, groups, system_of, fold_of)
    try:
        dev_feats = lr.build_features(candidates[candidates["query_idx"].isin(dev_gold.index)],
                                      labels, groups, table, dev_prefs)
    except ValueError as exc:
        raise click.ClickException(str(exc)) from exc
    if part == "dev":
        ranked = lr.cross_fitted_rerank(dev_feats, dev_gold, fold_of, seed=seed)
    else:
        learned = fr.learn_specimen_prefs(dev_gold, groups, system_of)
        feats = lr.build_features(candidates[candidates["query_idx"].isin(targets)], labels,
                                  groups, table, {int(q): learned for q in targets})
        ranked = lr.rank_with(lr.train(dev_feats, dev_gold, seed=seed), feats)
    if save_model is not None:
        import joblib

        save_model.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump({"model": lr.train(dev_feats, dev_gold, seed=seed),
                     "features": lr.FEATURES, "trained_on": "dev", "seed": seed}, save_model)

    out_dir.mkdir(parents=True, exist_ok=True)
    out = out_dir / f"candidates_{run_name}_{part}.parquet"
    ranked.to_parquet(out, index=False)
    metrics = {
        "stage": "learned_rerank", "model": "HistGradientBoosting on LOINC-family features",
        "input": str(candidates_path), "index": str(index_path), "part": part,
        "k": int(ranked["rank"].max()), "n_queries": int(ranked["query_idx"].nunique()),
        "trained_on": "dev, folds grouped by gold code" if part == "dev" else "all of dev",
        "folds": folds if part == "dev" else None, "seed": seed,
        "seconds": round(time.perf_counter() - start, 1), "candidates": str(out),
    }
    if part == "dev":  # the test part is scored once, in the final report
        part_gold = by_part["dev"]
        metrics["n_scorable"] = int(part_gold.notna().sum())
        metrics.update(_recall_metrics(ranked, part_gold))
        inp = candidates[candidates["query_idx"].isin(targets)]
        metrics.update({f"input_{k}": v for k, v in _recall_metrics(inp, part_gold).items()})
    metrics_path = out_dir / f"metrics_{run_name}_{part}.json"
    metrics_path.write_text(json.dumps(metrics, indent=2) + "\n")
    click.echo(json.dumps(metrics, indent=2))


@main.command("dictionary-review")
@click.option("--dir", "folder", type=click.Path(path_type=Path),
              default=Path("results/dictionary"), show_default=True,
              help="folder with abbreviations.tsv, synonyms.tsv, not_synonyms.tsv")
@click.option("--port", type=int, default=8767, show_default=True,
              help="port on 127.0.0.1 (the proposals quote LOINC text: localhost only)")
@click.option("--open/--no-open", "open_browser", default=True,
              help="open the page in the default browser")
@click.option("--decisions", "decisions_path", type=click.Path(path_type=Path),
              default=Path("tools/dictionary/decisions.json"), show_default=True,
              help="the reviewer's decisions (committed; no LOINC text beyond analyte names)")
@click.option("--write-approved", is_flag=True,
              help="no page: rebuild DIR/approved.tsv from the proposals and the decisions")
def dictionary_review_cmd(folder: Path, port: int, open_browser: bool, decisions_path: Path,
                          write_approved: bool) -> None:
    """A local page to accept, reject or edit the label-dictionary proposals.

    Decisions are saved at once to the decisions file; DIR/approved.tsv is
    rewritten with every accepted or edited entry. Ctrl-C stops it. With
    --write-approved, approved.tsv is rebuilt from proposals made again from
    the LOINC release (tools/dictionary/build_proposals.py and
    tools/loinc_families/specimen_exceptions.py --review-out DIR) and the
    committed decisions, without opening the page.
    """
    from lablink import dictionary_review as dr

    if write_approved and not decisions_path.exists():
        raise click.ClickException(f"{decisions_path} is missing")
    try:
        review = dr.DictionaryReview(folder, decisions_path)
    except FileNotFoundError as exc:
        raise click.ClickException(str(exc)) from exc
    if write_approved:
        unmatched = review.unmatched()
        if unmatched:
            raise click.ClickException(
                f"decisions without a proposal in {folder} (rebuilt from other inputs?): "
                + ", ".join(f"{t} {n}" for t, n in unmatched.items()))
        table = review.write_approved()
        click.echo(f"{len(table)} approved entries -> {review.approved_path}")
        return
    try:
        server = dr.make_server(review, port)
    except OSError as exc:
        raise click.ClickException(f"cannot listen on {dr.HOST}:{port}: {exc}") from exc
    url = f"http://{dr.HOST}:{server.server_address[1]}/"
    click.echo(f"dictionary review: {url}  (decisions -> {review.decisions_path}; Ctrl-C to stop)")
    if open_browser:
        import webbrowser

        webbrowser.open(url)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        click.echo("stopped")
    finally:
        server.server_close()


@main.command("adjudicate")
@click.option(
    "--candidates", "candidates_path", type=click.Path(path_type=Path), default=None,
    help="candidate table to adjudicate (default: the reranked hybrid candidates in OUT_DIR "
    "when they exist, otherwise OUT_DIR/candidates_hybrid.parquet)",
)
@click.option(
    "--data-dir", type=click.Path(path_type=Path), default=Path("data"), show_default=True
)
@click.option(
    "--catalog", "catalog_path", type=click.Path(exists=True, path_type=Path),
    default=Path("data/processed/loinc_catalog.parquet"), show_default=True,
)
@click.option(
    "--out-dir", type=click.Path(path_type=Path), default=Path("results"), show_default=True
)
@click.option(
    "--run", "run_name", default="adjudicate", show_default=True,
    help="names the outputs: OUT_DIR/candidates_<run>.parquet and OUT_DIR/metrics_<run>.json",
)
@click.option("--top-n", type=int, default=None, help="candidates shown per item (default 20)")
@click.option(
    "--model", default=None,
    help="Anthropic model id (default: claude-sonnet-5-5); with --backend local, the "
    "Ollama tag of a pulled model, e.g. qwen3:8b",
)
@click.option(
    "--effort", type=click.Choice(["low", "medium", "high", "xhigh", "max"]), default=None,
    help="thinking effort (default: medium); Anthropic backend only",
)
@click.option(
    "--backend", type=click.Choice(["anthropic", "local"]), default="anthropic",
    show_default=True,
    help="anthropic: the API. local: an Ollama server on this machine (no key, no API cost)",
)
@click.option(
    "--base-url", default=None,
    help="Ollama server for --backend local (default: http://127.0.0.1:11434)",
)
@click.option(
    "--think/--no-think", default=False,
    help="--backend local: let the model think before it answers (default: off)",
)
@click.option(
    "--json-schema/--no-json-schema", "json_schema", default=True,
    help="--backend local: hold the reply to the answer's JSON schema (default: on)",
)
@click.option(
    "--sample", type=int, default=None,
    help="adjudicate only this many randomly drawn scorable items (a paid trial run)",
)
@click.option("--seed", type=int, default=6854, show_default=True, help="seed for --sample")
@click.option(
    "--split", "split_path", type=click.Path(exists=True, path_type=Path), default=None,
    help="split JSON with itemid lists (e.g. tools/evaluation/split.json); use with --part",
)
@click.option(
    "--part", default=None,
    help="key in the split file whose itemids to adjudicate, e.g. dev. Tune prompts on dev only",
)
@click.option(
    "--workers", type=int, default=None,
    help="parallel calls (default: 4 for the API, 1 for --backend local)",
)
@click.option(
    "--prompt", "prompt_name", type=click.Choice(["plain", "pipeline"]), default="plain",
    show_default=True,
    help="plain: the usual system prompt. pipeline: one that explains the retrieval steps, "
    "for a candidate table with `note` and `item_note` columns "
    "(tools/dictionary/llm_prompt_inputs.py); its notes replace the Normalised line",
)
@click.option(
    "--notes/--no-notes", default=None,
    help="show the table's `note` and `item_note` columns in the prompt "
    "(default: with --prompt pipeline only)",
)
@click.option(
    "--keep-first-from", type=click.FloatRange(0, 1), default=None,
    help="keep the list's first code, without asking the model, where its score is at "
    "least this; for a table scored by the learned reranker (probabilities). Off by default",
)
def adjudicate_cmd(
    candidates_path: Path | None, data_dir: Path, catalog_path: Path, out_dir: Path,
    run_name: str, top_n: int | None, model: str | None, effort: str | None,
    backend: str, base_url: str | None, think: bool, json_schema: bool,
    sample: int | None, seed: int, split_path: Path | None, part: str | None,
    workers: int | None, prompt_name: str, notes: bool | None,
    keep_first_from: float | None,
) -> None:
    """Let an LLM pick one of the top candidates per item, or abstain. Costs API money.

    The model only ever sees the candidate list; an answer outside it is
    recorded as ABSTAIN. Needs ANTHROPIC_API_KEY (in .env). Try `--sample 25` first.
    With `--backend local` the same prompt goes to a model served by Ollama on
    this machine instead: no key and no API cost, but name the model with --model.
    """
    from lablink import adjudicate as adj
    from lablink import evaluate

    client = None
    if backend == "local":
        from lablink import local_llm

        if not model:
            raise click.UsageError("--backend local needs --model, e.g. --model qwen3:8b")
        if effort:
            raise click.UsageError("--effort is for the Anthropic backend; use --think")
        client = local_llm.OllamaClient(
            base_url or local_llm.DEFAULT_BASE_URL,
            schema=adj.ANSWER_SCHEMA if json_schema else None, think=think,
        )
        try:
            client.check(model)
            ollama_version = client.version()
        except (local_llm.LocalModelError, OSError) as exc:
            raise click.ClickException(str(exc)) from exc
        # not an Anthropic effort: it says how the local model was run, and it is
        # part of the answer-cache key, so thinking and non-thinking runs stay apart
        effort = ("think" if think else "no-think") + ("" if json_schema else "+free-text")

    candidates_path = _llm_input(candidates_path, out_dir)
    items, _, gold, queries = _load_items_and_queries(data_dir)
    catalog = pd.read_parquet(catalog_path)
    candidates = pd.read_parquet(candidates_path)
    notes = prompt_name == "pipeline" if notes is None else notes
    if notes:
        lacking = {"note", "item_note"} - set(candidates.columns)
        if lacking:
            raise click.UsageError(f"showing notes needs columns {sorted(lacking)} in "
                                   f"{candidates_path}")
    else:  # the plain prompt is the plain prompt, whatever the table carries
        candidates = candidates.drop(columns=["note", "item_note"], errors="ignore")
    if prompt_name == "pipeline":
        queries = None  # the item notes say what the search ran with
    if keep_first_from is not None:
        scores = candidates["score"].dropna()
        if len(scores) and not scores.between(0, 1).all():
            raise click.UsageError(
                f"--keep-first-from needs scores between 0 and 1 (the learned reranker's "
                f"probabilities); {candidates_path} has {scores.min():.3g} to {scores.max():.3g}")
    model_name = model or adj.DEFAULT_MODEL
    top_n = top_n or adj.DEFAULT_TOP_N
    effort = effort or adj.DEFAULT_EFFORT
    workers = workers or (1 if backend == "local" else 4)
    candidates, gold, sampled_itemids = _restrict_items(
        items, gold, candidates, split_path, part, sample, seed
    )
    n_items = int(candidates["query_idx"].nunique())
    click.echo(
        f"adjudicating {n_items:,} items from {candidates_path} with {model_name} "
        f"(top {top_n}, effort {effort})"
    )

    usage = adj.Usage()
    # answers are saved as they arrive, so a stopped run resumes without paying twice
    cache = adj.AnswerCache(out_dir / f"llm_cache_{run_name}.jsonl")
    start = time.perf_counter()
    try:
        adjudicated = adj.adjudicate(
            candidates, items, catalog, queries=queries, model_name=model_name, top_n=top_n,
            effort=effort, client=client, workers=workers, progress=True, usage=usage,
            cache=cache, system=adj.PROMPTS[prompt_name], keep_first_from=keep_first_from,
        )
    except RuntimeError as exc:
        raise click.ClickException(f"{exc}\nanswers so far are kept in {cache.path}") from exc
    seconds = time.perf_counter() - start

    out_dir.mkdir(parents=True, exist_ok=True)
    out = out_dir / f"candidates_{run_name}.parquet"
    metrics_path = out_dir / f"metrics_{run_name}.json"
    adjudicated.to_parquet(out, index=False)
    scored_gold = gold[gold.index.isin(adjudicated["query_idx"])]
    metrics = {
        "stage": "adjudicate",
        "model": model_name,
        "effort": effort,
        "input": str(candidates_path),
        "k": 1,
        "top_n": top_n,
        "prompt": prompt_name,
        "notes": notes,
        "keep_first_from": keep_first_from,
        "n_queries": n_items,
        "n_scorable": int(scored_gold.notna().sum()),
        "seconds": round(seconds, 1),
        **adj.summarise(adjudicated, gold),
        # the input stage's own top-1 on the same items, for a like-for-like comparison
        "input_recall_at_1": evaluate.precision_at_k(candidates, scored_gold, 1),
        f"input_recall_at_{top_n}": evaluate.precision_at_k(candidates, scored_gold, top_n),
        "usage": usage.as_dict(),  # tokens of this invocation only
        "answers_from_cache": cache.hits,
        "split": str(split_path) if split_path else None,
        "part": part,
        "sample": sample,
        "seed": seed if sample is not None else None,
        "sampled_itemids": sampled_itemids,
        "candidates": str(out),
    }
    if backend == "local":
        metrics["backend"] = "local"
        metrics["local"] = {
            "base_url": client.base_url,
            "ollama_version": ollama_version,
            "think": think,
            "json_schema": json_schema,
            "num_ctx": client.num_ctx,
            **client.timings.as_dict(),
        }
        if client.timings.max_prompt_tokens >= client.num_ctx - client.max_output_tokens:
            click.echo(
                f"WARNING: a prompt took {client.timings.max_prompt_tokens} tokens of the "
                f"{client.num_ctx}-token window; Ollama may have cut it", err=True,
            )
    metrics_path.write_text(json.dumps(metrics, indent=2) + "\n")
    click.echo(json.dumps({k: v for k, v in metrics.items() if k != "sampled_itemids"}, indent=2))
    click.echo(f"wrote {out} and {metrics_path}")


@main.command("llm-rank")
@click.option(
    "--candidates", "candidates_path", type=click.Path(path_type=Path), default=None,
    help="candidate table to rank (default: as for `adjudicate`)",
)
@click.option(
    "--data-dir", type=click.Path(path_type=Path), default=Path("data"), show_default=True
)
@click.option(
    "--catalog", "catalog_path", type=click.Path(exists=True, path_type=Path),
    default=Path("data/processed/loinc_catalog.parquet"), show_default=True,
)
@click.option(
    "--out-dir", type=click.Path(path_type=Path), default=Path("results"), show_default=True
)
@click.option(
    "--run", "run_name", default="llm_rank", show_default=True,
    help="names the outputs: candidates_<run>.parquet, metrics_<run>.json, llm_rank_log_<run>.tsv",
)
@click.option(
    "--shows", default="50,10", show_default=True,
    help="list size per round, e.g. 50,10: rank the top 50 and keep 10, then rank those 10",
)
@click.option("--model", default=None, help="Anthropic model id (default: claude-sonnet-5-5)")
@click.option(
    "--effort", type=click.Choice(["low", "medium", "high", "xhigh", "max"]), default=None,
    help="thinking effort (default: medium)",
)
@click.option("--sample", type=int, default=None, help="rank only this many random scorable items")
@click.option("--seed", type=int, default=6854, show_default=True, help="seed for --sample")
@click.option(
    "--split", "split_path", type=click.Path(exists=True, path_type=Path), default=None,
    help="split JSON with itemid lists; use with --part",
)
@click.option("--part", default=None, help="key in the split file whose itemids to rank, e.g. dev")
@click.option("--workers", type=int, default=4, show_default=True, help="parallel API calls")
def llm_rank_cmd(
    candidates_path: Path | None, data_dir: Path, catalog_path: Path, out_dir: Path,
    run_name: str, shows: str, model: str | None, effort: str | None,
    sample: int | None, seed: int, split_path: Path | None, part: str | None, workers: int,
) -> None:
    """Let an LLM rank the top candidates per item in shrinking rounds. Costs API money.

    Experimental. The model can only reorder the candidates it is shown.
    Needs ANTHROPIC_API_KEY (in .env). Try `--sample 25` first.
    """
    from lablink import adjudicate as adj
    from lablink import llm_rank

    try:
        sizes = tuple(int(x) for x in shows.split(","))
    except ValueError as exc:
        raise click.ClickException(f"--shows needs comma-separated numbers: {shows!r}") from exc
    candidates_path = _llm_input(candidates_path, out_dir)
    items, _, gold, _ = _load_items_and_queries(data_dir)
    catalog = pd.read_parquet(catalog_path)
    candidates = pd.read_parquet(candidates_path)
    model_name = model or adj.DEFAULT_MODEL
    effort = effort or adj.DEFAULT_EFFORT
    candidates, gold, sampled_itemids = _restrict_items(
        items, gold, candidates, split_path, part, sample, seed
    )
    n_items = int(candidates["query_idx"].nunique())
    click.echo(
        f"ranking {n_items:,} items from {candidates_path} with {model_name} "
        f"(rounds {sizes}, effort {effort})"
    )

    usage = adj.Usage()
    # answers are saved as they arrive, so a stopped run resumes without paying twice
    cache = adj.AnswerCache(out_dir / f"llm_cache_{run_name}.jsonl")
    start = time.perf_counter()
    try:
        ranked, log = llm_rank.cascade(
            candidates, items, catalog, shows=sizes, model_name=model_name, effort=effort,
            workers=workers, progress=True, usage=usage, cache=cache,
        )
    except (RuntimeError, ValueError) as exc:
        raise click.ClickException(f"{exc}\nanswers so far are kept in {cache.path}") from exc
    seconds = time.perf_counter() - start

    out_dir.mkdir(parents=True, exist_ok=True)
    out = out_dir / f"candidates_{run_name}.parquet"
    metrics_path = out_dir / f"metrics_{run_name}.json"
    log_path = out_dir / f"llm_rank_log_{run_name}.tsv"
    ranked.to_parquet(out, index=False)
    log.to_csv(log_path, sep="\t", index=False)
    scored_gold = gold[gold.index.isin(ranked["query_idx"])]
    outcomes = log.groupby("round")["outcome"].value_counts()
    metrics = {
        "stage": "llm_rank",
        "model": model_name,
        "effort": effort,
        "input": str(candidates_path),
        "k": int(ranked["rank"].max()) if len(ranked) else 0,
        "shows": list(sizes),
        "n_queries": n_items,
        "n_scorable": int(scored_gold.notna().sum()),
        "seconds": round(seconds, 1),
        **_recall_metrics(ranked, scored_gold),
        # the input stage's own recall on the same items, for a like-for-like comparison
        **{f"input_{k}": v for k, v in _recall_metrics(candidates, scored_gold).items()},
        "outcomes": {f"round{r}_{o}": int(n) for (r, o), n in outcomes.items()},
        "invalid_numbers": int(log["n_invalid"].sum()),
        "usage": usage.as_dict(),  # tokens of this invocation only
        "answers_from_cache": cache.hits,
        "split": str(split_path) if split_path else None,
        "part": part,
        "sample": sample,
        "seed": seed if sample is not None else None,
        "sampled_itemids": sampled_itemids,
        "candidates": str(out),
    }
    metrics_path.write_text(json.dumps(metrics, indent=2) + "\n")
    click.echo(json.dumps({k: v for k, v in metrics.items() if k != "sampled_itemids"}, indent=2))
    click.echo(f"wrote {out}, {metrics_path} and {log_path}")


@main.command()
@click.argument("candidates_path", type=click.Path(path_type=Path), required=False, default=None)
@click.option(
    "--stage", default=None,
    help="stage name: picks OUT_DIR/candidates_<stage>.parquet when no path is given and "
    "labels the output (default: retrieval, or taken from the file name)",
)
@click.option(
    "--data-dir", type=click.Path(path_type=Path), default=Path("data"), show_default=True
)
@click.option(
    "--catalog", "catalog_path", type=click.Path(exists=True, path_type=Path),
    default=Path("data/processed/loinc_catalog.parquet"), show_default=True,
)
@click.option(
    "--loinc", "loinc_path", type=click.Path(exists=True, path_type=Path), default=None,
    help="full LOINC zip/csv for the absent-code breakdown (default: data/raw/Loinc_*.zip)",
)
@click.option("-k", "top_k", type=int, default=5, show_default=True, help="miss: gold not in top-k")
@click.option(
    "--out-dir", type=click.Path(path_type=Path), default=Path("results"), show_default=True
)
def errors(
    candidates_path: Path | None, stage: str | None, data_dir: Path, catalog_path: Path,
    loinc_path: Path | None, top_k: int, out_dir: Path,
) -> None:
    """Error analysis for a candidate table: misses at top-k and the recall ceiling.

    CANDIDATES_PATH defaults to OUT_DIR/candidates_<stage>.parquet, so
    `lablink errors --stage rerank` analyses the reranked output. Writes
    OUT_DIR/errors_<stage>.tsv (one row per scorable item whose gold code is
    not in the top-k) and OUT_DIR/recall_ceiling.json (how many gold codes
    exist in the catalog at all, and why the others do not).
    """
    from lablink import catalog as catalog_mod
    from lablink import evaluate

    if candidates_path is None:
        stage = stage or "retrieval"
        candidates_path = out_dir / f"candidates_{stage}.parquet"
    if not candidates_path.exists():
        raise click.ClickException(
            f"no candidate table at {candidates_path}; run `lablink {stage or 'retrieve'}` first"
        )
    if stage is None:
        stage = candidates_path.stem.removeprefix("candidates_")
    items, gold_table, gold, queries = _load_items_and_queries(data_dir)
    catalog = pd.read_parquet(catalog_path)
    candidates = pd.read_parquet(candidates_path)

    report = evaluate.error_report(items, queries, gold_table, candidates, catalog, k=top_k)
    out_dir.mkdir(parents=True, exist_ok=True)
    tsv = out_dir / f"errors_{stage}.tsv"
    report.to_csv(tsv, sep="\t", index=False)
    click.echo(f"{len(report)} of {int(gold.notna().sum())} scorable items missed at top-{top_k}")
    click.echo(f"  gold never retrieved: {int(report['gold_rank'].isna().sum())}")
    click.echo(f"  gold absent from catalog: {int((~report['gold_in_catalog']).sum())}")
    click.echo(f"wrote {tsv}")

    if loinc_path is None:
        zips = sorted((data_dir / "raw").glob("Loinc_*.zip"))
        loinc_path = zips[-1] if zips else None
    table = catalog_mod.read_loinc_table(loinc_path) if loinc_path else None
    ceiling = evaluate.recall_ceiling(gold, catalog["loinc"], table)
    ceiling["catalog"] = str(catalog_path)
    ceiling["loinc_table"] = str(loinc_path) if loinc_path else None
    ceiling_path = out_dir / "recall_ceiling.json"
    ceiling_path.write_text(json.dumps(ceiling, indent=2) + "\n")
    click.echo(json.dumps(ceiling, indent=2))
    click.echo(f"wrote {ceiling_path}")


@main.command("movement")
@click.option(
    "--before", "before_path", type=click.Path(exists=True, path_type=Path),
    default=Path("results/candidates_retrieval.parquet"), show_default=True,
    help="candidate table before the reordering stage",
)
@click.option(
    "--after", "after_path", type=click.Path(exists=True, path_type=Path),
    default=Path("results/candidates_rerank.parquet"), show_default=True,
    help="the same candidates after the reordering stage",
)
@click.option(
    "--data-dir", type=click.Path(path_type=Path), default=Path("data"), show_default=True
)
@click.option(
    "--out", type=click.Path(path_type=Path),
    default=Path("results/rerank_movement.json"), show_default=True,
)
def movement(before_path: Path, after_path: Path, data_dir: Path, out: Path) -> None:
    """Where a reranker moved each scorable item's gold code, from two saved tables.

    Counts items whose gold code sat at rank 6-50 before and reached the top
    1, 5 or 20 after, items the reranker demoted from the top 1 or top 5, and
    gold codes beyond the list (which a reorder cannot reach).
    """
    from lablink import evaluate

    _, _, gold, _ = _load_items_and_queries(data_dir)
    moved = evaluate.rerank_movement(
        pd.read_parquet(before_path), pd.read_parquet(after_path), gold
    )
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(moved, indent=2) + "\n")
    click.echo(json.dumps(moved, indent=2))
    click.echo(f"wrote {out}")


@main.command("confidence")
@click.option(
    "--candidates", "candidates_path", type=click.Path(exists=True, path_type=Path),
    default=Path("results/candidates_rerank_hybrid.parquet"), show_default=True,
    help="a saved reranked candidate table",
)
@click.option(
    "--data-dir", type=click.Path(path_type=Path), default=Path("data"), show_default=True
)
@click.option(
    "--out", type=click.Path(path_type=Path), default=None,
    help="TSV to write (default: confidence_<run>.tsv next to the candidates)",
)
def confidence_cmd(candidates_path: Path, data_dir: Path, out: Path | None) -> None:
    """Per-item top1 - top2 margin with correctness, from a saved table (no model is run).

    Writes the same table `lablink rerank --confidence` writes, so the review
    threshold can be recomputed from a saved run.
    """
    from lablink import rerank

    items, _, gold, _ = _load_items_and_queries(data_dir)
    table = rerank.confidence_table(pd.read_parquet(candidates_path), items, gold)
    run = candidates_path.stem.removeprefix("candidates_")
    out = out or candidates_path.with_name(f"confidence_{run}.tsv")
    out.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(out, sep="\t", index=False)
    click.echo(f"{len(table)} items, {int(table['correct'].notna().sum())} scorable; wrote {out}")


@main.command("export-queue")
@click.option(
    "--errors", "errors_path", type=click.Path(exists=True, path_type=Path),
    default=Path("results/errors_retrieval.tsv"), show_default=True,
    help="miss table from `lablink errors` (retrieval stage)",
)
@click.option(
    "--candidates", "candidates_path", type=click.Path(exists=True, path_type=Path),
    default=Path("results/candidates_rerank.parquet"), show_default=True,
)
@click.option(
    "--catalog", "catalog_path", type=click.Path(exists=True, path_type=Path),
    default=Path("data/processed/loinc_catalog.parquet"), show_default=True,
)
@click.option(
    "--out", type=click.Path(path_type=Path),
    default=Path("results/labeling_queue.json"), show_default=True,
)
@click.option(
    "--calibration-out", type=click.Path(path_type=Path),
    default=Path("tools/labeling/calibration_ids.json"), show_default=True,
)
@click.option("--n-calibration", type=int, default=50, show_default=True)
@click.option("--seed", type=int, default=None, help="calibration draw (default: 6854)")
@click.option("--top", type=int, default=5, show_default=True, help="reranked candidates per item")
def export_queue(
    errors_path: Path, candidates_path: Path, catalog_path: Path, out: Path,
    calibration_out: Path, n_calibration: int, seed: int | None, top: int,
) -> None:
    """Write the labelling tool's queue (one record per miss) and its calibration ids.

    The queue holds LOINC long names, so it stays in results/ and is shared
    only through the private labelling artifact (tools/labeling/README.md).
    """
    from lablink import labeling

    seed = labeling.CALIBRATION_SEED if seed is None else seed
    errors_table = pd.read_csv(errors_path, sep="\t")
    records = labeling.build_queue(
        errors_table, pd.read_parquet(candidates_path), pd.read_parquet(catalog_path), top=top
    )
    queue = {
        "errors": errors_path.as_posix(),
        "candidates": candidates_path.as_posix(),
        "top": top,
        "n_items": len(records),
        "items": records,
    }
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(
        json.dumps(queue, separators=(",", ":"), ensure_ascii=False) + "\n",
        encoding="utf-8", newline="\n",
    )
    click.echo(f"{len(records)} items -> {out}")

    ids = labeling.calibration_sample(errors_table, n=n_calibration, seed=seed)
    calibration = {
        "seed": seed,
        "strata": list(labeling.CALIBRATION_STRATA),
        "source": errors_path.as_posix(),
        "n": len(ids),
        "itemids": ids,
    }
    calibration_out.parent.mkdir(parents=True, exist_ok=True)
    calibration_out.write_text(json.dumps(calibration, indent=2) + "\n", newline="\n")
    picked = errors_table[errors_table["itemid"].isin(ids)]
    click.echo(f"{len(ids)} calibration items -> {calibration_out}")
    click.echo(picked.groupby(list(labeling.CALIBRATION_STRATA)).size().to_string())


@main.group("annotations")
def annotations_group() -> None:
    """Hand-made labels in annotations/: validate them and summarise."""


@annotations_group.command("check")
@click.option(
    "--labels", "labels_path", type=click.Path(exists=True, path_type=Path),
    default=Path("annotations/error_labels_retrieval.tsv"), show_default=True,
)
@click.option(
    "--queue", "queue_path", type=click.Path(exists=True, path_type=Path),
    default=Path("results/labeling_queue.json"), show_default=True,
    help="labeling_queue.json, or the errors_retrieval.tsv it was made from",
)
@click.option(
    "--calibration-ids", "calibration_ids_path", type=click.Path(exists=True, path_type=Path),
    default=Path("tools/labeling/calibration_ids.json"), show_default=True,
)
@click.option(
    "--calibration-labels", "calibration_path", type=click.Path(path_type=Path),
    default=Path("annotations/error_labels_calibration.tsv"), show_default=True,
    help="one row per calibration item and reviewer; skipped when absent",
)
@click.option(
    "--out", type=click.Path(path_type=Path),
    default=Path("results/annotation_check.json"), show_default=True,
)
def annotations_check(
    labels_path: Path, queue_path: Path, calibration_ids_path: Path, calibration_path: Path,
    out: Path,
) -> None:
    """Validate the error labels; print category counts and calibration agreement.

    Fails when the label file lacks a column, misses or repeats a queue itemid,
    has rows outside the queue, or uses a category outside the allowed set.
    Blank error_category cells are allowed: they are items not labelled yet.
    """
    from lablink import annotations as ann

    labels = ann.read_tsv(labels_path)
    problems = ann.check_labels(labels, ann.queue_itemids(queue_path))
    summary: dict = {"labels": labels_path.as_posix(), "n_rows": int(len(labels))}
    if "error_category" in labels.columns:
        counts = ann.category_counts(labels)
        n_labelled = int(counts["n"].sum())
        # to_json writes NaN (share of nothing) as null, keeping the summary valid JSON
        summary |= {"n_labelled": n_labelled,
                    "categories": json.loads(counts.to_json(orient="records"))}
        click.echo(f"{labels_path}: {len(labels)} rows, {n_labelled} labelled")
        click.echo(counts.to_string(index=False, float_format=lambda v: f"{v:.3f}"))

    calibration_ids = json.loads(calibration_ids_path.read_text())["itemids"]
    if calibration_path.exists():
        calib = ann.read_tsv(calibration_path)
        problems += [f"calibration: {p}" for p in ann.check_calibration(calib, calibration_ids)]
        pairs = ann.agreement(calib, calibration_ids) if "reviewer" in calib.columns else []
        summary |= {"calibration_labels": calibration_path.as_posix(),
                    "agreement": json.loads(pd.DataFrame(pairs).to_json(orient="records"))}
        if not pairs:
            click.echo("calibration: fewer than two reviewers so far, no agreement yet")
        for p in pairs:
            click.echo(
                f"calibration: {p['reviewer_a']} vs {p['reviewer_b']}: {p['n']} of "
                f"{len(calibration_ids)} items labelled by both, agreement {p['agreement']:.3f}, "
                f"Cohen's kappa {p['kappa']:.3f}"
            )
    else:
        click.echo(f"calibration: no {calibration_path} yet")

    summary["problems"] = problems
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(summary, indent=2) + "\n")
    click.echo(f"wrote {out}")
    if problems:
        raise click.ClickException("\n".join(["the label files have problems:", *problems]))


ABLATION_COLUMNS = [
    "run", "stage", "model", "k", "part", "sample", "n_scorable",
    "recall@1", "recall@5", "recall@20", "recall@50", "abstention_rate", "precision_answered",
    "seconds",
]
_STAGE_ORDER = {"retrieval": 0, "hybrid": 1, "rerank": 2, "learned_rerank": 3, "llm_rank": 4,
                "adjudicate": 5}


def _ablation_row(path: Path) -> dict:
    """One ablation row from a metrics_<run>.json file.

    The first retrieval run wrote precision_at_k; with one gold code per item
    that is the same number as recall@k, so both spellings are read. part is
    `all` for a run over every item; an LLM run names its part and, when it
    asked only some of that part's items, the sample size. Abstention rate
    and precision when answering are written by the LLM stages only.
    """
    m = json.loads(path.read_text())
    run = path.stem.removeprefix("metrics_")
    row = {
        "run": run,
        "stage": m.get("stage", run.split("_")[0]),
        "model": m.get("model"),
        "k": m.get("k"),
        "part": m.get("part") or "all",
        "sample": m.get("sample"),
        "n_scorable": m.get("n_scorable"),
        "abstention_rate": m.get("abstention_rate"),
        "precision_answered": m.get("precision_answered"),
        "seconds": m.get("seconds"),
    }
    for k in RECALL_CUTOFFS:
        row[f"recall@{k}"] = m.get(f"recall_at_{k}", m.get(f"precision_at_{k}"))
    return row


@main.command()
@click.option(
    "--results-dir", type=click.Path(path_type=Path), default=Path("results"), show_default=True
)
@click.option(
    "--out", type=click.Path(path_type=Path), default=None,
    help="TSV to write (default RESULTS_DIR/ablation.tsv)",
)
def ablation(results_dir: Path, out: Path | None) -> None:
    """Collect every RESULTS_DIR/metrics_*.json into one recall@k table, in pipeline order.

    Every run as it was scored when it was made, so the rows are not all over
    the same items: `part`, `sample` and `n_scorable` say which. For the
    stages side by side on the same items use `lablink ablation-by-split`.
    """
    files = sorted(results_dir.glob("metrics_*.json"))
    if not files:
        raise click.ClickException(f"no metrics_*.json in {results_dir}")
    rows = [_ablation_row(p) for p in files]
    rows.sort(key=lambda r: (_STAGE_ORDER.get(r["stage"], 99), "_v" not in r["run"], r["run"]))
    table = pd.DataFrame(rows, columns=ABLATION_COLUMNS)
    table["sample"] = table["sample"].astype("Int64")  # a count, blank for a whole part
    out = out or results_dir / "ablation.tsv"
    out.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(out, sep="\t", index=False)
    click.echo(table.to_string(index=False, float_format=lambda v: f"{v:.3f}"))
    click.echo(f"wrote {out}")


ABLATION_BY_SPLIT_COLUMNS = [
    "run", "stage", "model", "k", "part", "n_scorable",
    "recall@1", "recall@5", "recall@20", "recall@50", "abstention_rate", "precision_answered",
]


def _candidate_runs(results_dir: Path) -> list[tuple[str, Path]]:
    """(run, candidates path) for every RESULTS_DIR/candidates_<run>.parquet."""
    return [(p.stem.removeprefix("candidates_"), p)
            for p in sorted(results_dir.glob("candidates_*.parquet"))]


@main.command("ablation-by-split")
@click.option(
    "--results-dir", type=click.Path(path_type=Path), default=Path("results"), show_default=True
)
@click.option(
    "--data-dir", type=click.Path(path_type=Path), default=Path("data"), show_default=True
)
@click.option(
    "--split", "split_path", type=click.Path(exists=True, path_type=Path),
    default=Path("tools/evaluation/split.json"), show_default=True,
)
@click.option(
    "--out", type=click.Path(path_type=Path), default=None,
    help="TSV to write (default RESULTS_DIR/ablation_by_split.tsv)",
)
def ablation_by_split(
    results_dir: Path, data_dir: Path, split_path: Path, out: Path | None
) -> None:
    """Recall@k on the dev and test items for every RESULTS_DIR/candidates_<run>.parquet.

    Recomputed from the candidate tables, so it covers runs that were
    scored before the split existed; `all` repeats the ablation row as a
    check. Stage and model come from metrics_<run>.json when it exists.

    A run is scored on a part only when it has an answer for every scorable
    item of that part, so every row of one part is over the same items. An
    LLM run made on the dev items gets a dev row and no other; a run on a
    sample of a part gets no row and is listed after the table. The LLM
    stages can decline to answer: abstention_rate and precision_answered say
    how often and how good the answers are (0 and recall@1 for a stage that
    always answers).
    """
    from lablink import split as split_mod

    runs = _candidate_runs(results_dir)
    if not runs:
        raise click.ClickException(f"no candidates_*.parquet in {results_dir}")
    items, _, gold, _ = _load_items_and_queries(data_dir)
    parts = {"all": gold} | split_mod.gold_by_part(gold, items, split_mod.read_split(split_path))
    rows, not_scored = [], []
    for run, path in runs:
        metrics_path = results_dir / f"metrics_{run}.json"
        info = _ablation_row(metrics_path) if metrics_path.exists() else {
            "run": run, "stage": run.split("_")[0], "model": None}
        candidates = pd.read_parquet(path)
        answered_items = set(candidates.loc[candidates["rank"].eq(1), "query_idx"])
        for part, part_gold in parts.items():
            scorable = part_gold.dropna()
            covered = int(scorable.index.isin(answered_items).sum())
            if covered < len(scorable):
                # `all` is incomplete for every run made on one part; report dev and test only
                if covered and part != "all":
                    not_scored.append(f"{run}: {covered} of the {len(scorable)} {part} items")
                continue
            recall = _recall_metrics(candidates, part_gold)
            rows.append({
                "run": run, "stage": info["stage"], "model": info["model"],
                "k": int(candidates["rank"].max()), "part": part,
                "n_scorable": len(scorable),
                **{f"recall@{k}": recall.get(f"recall_at_{k}") for k in RECALL_CUTOFFS},
                **_answer_metrics(candidates, part_gold),
            })
    if not rows:
        raise click.ClickException("no candidate table covers a whole part")
    rows.sort(key=lambda r: (_STAGE_ORDER.get(r["stage"], 99), "_v" not in r["run"], r["run"],
                             list(parts).index(r["part"])))
    table = pd.DataFrame(rows, columns=ABLATION_BY_SPLIT_COLUMNS)
    out = out or results_dir / "ablation_by_split.tsv"
    out.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(out, sep="\t", index=False)
    click.echo(table.to_string(index=False, float_format=lambda v: f"{v:.3f}"))
    if not_scored:
        click.echo("not scored (the run covers only part of the items):")
        for line in not_scored:
            click.echo(f"  {line}")
    click.echo(f"wrote {out}")


DEFAULT_DB = Path("results/lablink.duckdb")


@main.command("load-predictions")
@click.argument("candidates_path", type=click.Path(exists=True, path_type=Path))
@click.option(
    "--confidence", "confidence_path", type=click.Path(exists=True, path_type=Path), default=None,
    help="per-item margins written by `lablink rerank` (confidence_<run>.tsv); "
    "only itemid and margin are read",
)
@click.option(
    "--run", "run_id", default=None,
    help="name of the run in the database (default: the file name without candidates_)",
)
@click.option(
    "--stage", default=None,
    help="pipeline stage (default: from metrics_<run>.json next to the table, "
    "else the first word of the run name)",
)
@click.option(
    "--input-run", default=None,
    help="for an adjudication table: the loaded run whose candidates the model chose from",
)
@click.option("--top", type=int, default=None, help="keep the best TOP candidates per item only")
@click.option(
    "--split", "split_path", type=click.Path(exists=True, path_type=Path), default=None,
    help="split JSON with itemid lists (tools/evaluation/split.json); use with --part",
)
@click.option("--part", default=None, help="load only this part's items, e.g. dev")
@click.option("--replace", is_flag=True, help="load again a run that has no review decisions yet")
@click.option(
    "--data-dir", type=click.Path(path_type=Path), default=Path("data"), show_default=True
)
@click.option("--db", "db_path", type=click.Path(path_type=Path), default=DEFAULT_DB,
              show_default=True)
def load_predictions(
    candidates_path: Path, confidence_path: Path | None, run_id: str | None, stage: str | None,
    input_run: str | None, top: int | None, split_path: Path | None, part: str | None,
    replace: bool, data_dir: Path, db_path: Path,
) -> None:
    """Load one stage's candidate table into the DuckDB store, for `lablink review`.

    CANDIDATES_PATH is a results/candidates_<run>.parquet. A reranked table
    goes with its --confidence file; an adjudication table goes with
    --input-run, after that run has been loaded. The curated mapping is not
    read and never enters the database.
    """
    from lablink import db, normalize
    from lablink import split as split_mod

    if (split_path is None) != (part is None):
        raise click.ClickException("--split and --part go together")
    file_run = candidates_path.stem.removeprefix("candidates_")
    run_id = run_id or file_run
    metrics_path = candidates_path.with_name(f"metrics_{file_run}.json")
    if stage is None:
        stage = (_ablation_row(metrics_path) if metrics_path.exists()
                 else {"stage": file_run.split("_")[0]})["stage"]
    items = data.load_labitems(data_dir / "raw" / "d_labitems.csv.gz")
    try:
        predictions = db.to_predictions(pd.read_parquet(candidates_path), items["itemid"], top=top)
        if split_path is not None:
            parts = split_mod.read_split(split_path)
            if part not in parts:
                raise ValueError(f"{split_path} has no part called {part!r}")
            predictions = predictions[predictions["itemid"].isin(parts[part])]
        confidence = None
        if confidence_path is not None:
            confidence = db.to_confidence(pd.read_csv(confidence_path, sep="\t"), predictions)
        kept = items[items["itemid"].isin(predictions["itemid"])]
        kept = kept.assign(query_text=[
            normalize.build_query(r.label, r.fluid, r.category)
            for r in kept[["label", "fluid", "category"]].itertuples(index=False)
        ])
        con = db.init_db(db_path)
        try:
            db.load_items(con, kept)
            n_rows = db.load_run(
                con, predictions, run_id=run_id, stage=stage, input_run=input_run,
                source=candidates_path.as_posix(), confidence=confidence, replace=replace,
            )
        finally:
            con.close()
    except ValueError as exc:
        raise click.ClickException(str(exc)) from exc
    n_conf = 0 if confidence is None else int(confidence["itemid"].isin(kept["itemid"]).sum())
    click.echo(
        f"run {run_id} (stage {stage}): {n_rows:,} predictions for {len(kept):,} items, "
        f"{n_conf:,} with a confidence -> {db_path}"
    )


@main.command("review")
@click.option("--reviewer", default=None, help="your name; stored with every decision")
@click.option("--run", "run_id", default=None, help="run to review (default: the only one loaded)")
@click.option(
    "--threshold", type=float, default=None,
    help="queue the items whose confidence is below this, plus every item without a "
    "confidence. No default: without it every item is queued",
)
@click.option("--limit", type=int, default=50, show_default=True,
              help="most items shown in one session")
@click.option("--top", type=int, default=10, show_default=True,
              help="candidates shown per item; m shows that many more")
@click.option(
    "--agree-with", multiple=True,
    help="loaded run whose top code is compared with this run's; items where any of them "
    "differs are reviewed first. Repeat for more runs",
)
@click.option("--revisit-skipped", is_flag=True, help="show skipped items again")
@click.option("--summary", "summary_only", is_flag=True,
              help="print the run's decision counts and stop")
@click.option(
    "--catalog", "catalog_path", type=click.Path(path_type=Path),
    default=Path("data/processed/loinc_catalog.parquet"), show_default=True,
    help="local LOINC catalog, for the candidates' long names and axes",
)
@click.option("--db", "db_path", type=click.Path(path_type=Path), default=DEFAULT_DB,
              show_default=True)
def review_cmd(
    reviewer: str | None, run_id: str | None, threshold: float | None, limit: int, top: int,
    agree_with: tuple[str, ...], revisit_skipped: bool, summary_only: bool, catalog_path: Path,
    db_path: Path,
) -> None:
    """Review a loaded run by hand: accept, choose another candidate, or skip.

    Shows each queued item's label, fluid and category with its candidates
    and their LOINC long names and axes. Every decision is saved as it is
    made (reviewer, time, note) and decided items are not shown again, so a
    session can be stopped with q and resumed. A skipped item stays
    unmapped and is counted. Load the run first with `lablink load-predictions`.
    """
    from lablink import db, review

    if not db_path.exists():
        raise click.ClickException(
            f"no database at {db_path}; load a run first with `lablink load-predictions`"
        )
    try:
        if summary_only:
            con = db.init_db(db_path)
            try:
                run_id = review.resolve_run(con, run_id)
                counts = review.summary(con, run_id, threshold)
            finally:
                con.close()
            click.echo(json.dumps({"run": run_id, "threshold": threshold, **counts}, indent=2))
            return
        if not (reviewer or "").strip():
            raise click.ClickException("--reviewer is needed; it is stored with every decision")
        if not catalog_path.exists():
            raise click.ClickException(
                f"catalog not found at {catalog_path}. Build it first:\n"
                "  lablink build-catalog --loinc data/raw/Loinc_<version>.zip"
            )
        review.review_session(
            db_path, reviewer, threshold, limit, run_id=run_id,
            catalog=pd.read_parquet(catalog_path), top=top, agree_with=agree_with,
            revisit_skipped=revisit_skipped, say=click.echo,
        )
    except ValueError as exc:
        raise click.ClickException(str(exc)) from exc


if __name__ == "__main__":
    main()
