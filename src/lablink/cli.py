"""Command-line entry point: `lablink <command>`."""
from __future__ import annotations

import json
from pathlib import Path

import click

from lablink import data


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


if __name__ == "__main__":
    main()
