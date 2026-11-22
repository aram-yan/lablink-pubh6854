"""Does a local model already know the MIMIC-to-LOINC mapping? A closed-book probe.

The gold mapping is a public file, so a model may have seen it in training.
This asks the model for the LOINC code of dev items WITHOUT a candidate list,
in two ways:

  itemid  only the MIMIC itemid, a number that carries no meaning: a right
          answer can only come from a memorised mapping
  label   label, fluid and category as in the pipeline, but no candidates:
          what the model produces from memory alone (LOINC knowledge it may
          fairly have, plus anything memorised)

    python tools/local_llm/probe_memorization.py MODEL [MODEL ...] [--n 50]

Dev items only (tools/evaluation/split.json), drawn with seed 6854. The model
is told to give its best answer, so the match rate is an upper reading.
Output: RESULTS_DIR/local_memorization_probe.tsv (one row per model and
probe) and RESULTS_DIR/local_memorization_probe_items.tsv (every answer).
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

from lablink import local_llm
from lablink.cli import _load_items_and_queries

SYSTEM = (
    "You answer questions about LOINC codes for laboratory tests. A LOINC code is a "
    "number of up to five digits, a hyphen and one check digit. Always give your best "
    'answer, even when unsure. Reply with one JSON object and nothing else: {"loinc": "<code>"}'
)
SCHEMA = {"type": "object", "properties": {"loinc": {"type": "string"}}, "required": ["loinc"]}
WELL_FORMED = re.compile(r"^\d{1,5}-\d$")


def prompts(row) -> dict[str, str]:
    return {
        "itemid": "MIMIC-IV hospital database, table d_labitems. Which LOINC code is "
                  f"itemid {int(row.itemid)} mapped to?",
        "label": "Which LOINC code is this hospital laboratory item?\n"
                 f"Label: {row.label}\nFluid: {row.fluid}\nCategory: {row.category}",
    }


def answer(client, model: str, prompt: str) -> str:
    reply = client.messages.create(
        model=model, max_tokens=64, system=SYSTEM,
        messages=[{"role": "user", "content": prompt}],
    )
    text = "".join(block.text for block in reply.content)
    try:
        return str(json.loads(text).get("loinc", "")).strip()
    except (json.JSONDecodeError, AttributeError):
        return text.strip()[:40]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("models", nargs="+")
    parser.add_argument("--n", type=int, default=50)
    parser.add_argument("--seed", type=int, default=6854)
    parser.add_argument("--base-url", default=local_llm.DEFAULT_BASE_URL)
    parser.add_argument("--results-dir", type=Path, default=Path("results"))
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--split", type=Path, default=Path("tools/evaluation/split.json"))
    args = parser.parse_args()

    items, _, gold, _ = _load_items_and_queries(args.data_dir)
    dev = set(json.loads(args.split.read_text())["dev"])
    pool = items.index[items["itemid"].isin(dev) & gold.notna().to_numpy()].to_numpy()
    picked = np.sort(np.random.default_rng(args.seed).choice(pool, min(args.n, len(pool)), False))
    catalog = set(pd.read_parquet(args.data_dir / "processed/loinc_catalog.parquet")["loinc"])
    unload = local_llm.http_transport(120)

    rows = []
    for model in args.models:
        client = local_llm.OllamaClient(args.base_url, schema=SCHEMA, think=False)
        client.check(model)
        for done, q in enumerate(picked, start=1):
            row = items.iloc[int(q)]
            for probe, prompt in prompts(row).items():
                given = answer(client, model, prompt)
                rows.append({
                    "model": model, "probe": probe, "itemid": int(row.itemid),
                    "label": row.label, "answer": given, "gold": gold[int(q)],
                    "well_formed": bool(WELL_FORMED.match(given)),
                    "in_catalog": given in catalog, "match": given == gold[int(q)],
                })
            print(f"{model}: {done}/{len(picked)}", end="\r", flush=True)
        print()
        unload("POST", f"{args.base_url}/api/generate", {"model": model, "keep_alive": 0})

    answers = pd.DataFrame(rows)
    answers.to_csv(args.results_dir / "local_memorization_probe_items.tsv", sep="\t", index=False)
    summary = (
        answers.groupby(["model", "probe"], sort=False)
        .agg(n=("match", "size"), well_formed=("well_formed", "sum"),
             in_catalog=("in_catalog", "sum"), distinct_answers=("answer", "nunique"),
             match=("match", "sum"))
        .reset_index()
    )
    out = args.results_dir / "local_memorization_probe.tsv"
    summary.to_csv(out, sep="\t", index=False)
    print(summary.to_string(index=False))
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
