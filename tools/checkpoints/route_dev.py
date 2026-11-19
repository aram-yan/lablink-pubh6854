"""Checkpoint for the LLM adjudication step, measured on the dev split.

Which adjudicated items would a person read under each routing rule, and how many
wrong codes would be accepted without being read? Reads existing results only
(no API calls), dev items only (the adjudication tables hold only dev items).

    conda run -n lablink python tools/checkpoints/route_dev.py

Writes results/checkpoint_routing_dev.tsv. Before reporting, it recomputes
recall@1 of the Sonnet adjudicator and of the reranker top-1 and checks them
against results/metrics_adjudicate_dev.json.
"""
import json
from pathlib import Path

import pandas as pd

from lablink import data

ROOT = Path(__file__).resolve().parents[2]
RES = ROOT / "results"


def top1(name: str) -> pd.DataFrame:
    d = pd.read_parquet(RES / f"{name}.parquet")
    return d[d["rank"] == 1].set_index("query_idx")


def main() -> None:
    raw = ROOT / "data" / "raw"
    items = data.load_labitems(raw / "d_labitems.csv.gz")
    gold = data.gold_series(items, data.load_gold(raw / "d_labitems_to_loinc.csv"))
    sonnet, haiku = top1("candidates_adjudicate_dev"), top1("candidates_adjudicate_haiku_dev")
    rerank = top1("candidates_rerank_hybrid")
    idx = sonnet.index
    assert set(idx) == set(haiku.index), "the two adjudication runs cover different items"
    g = gold.reindex(idx)
    assert g.notna().all(), "every adjudicated dev item should have a gold code"
    s, h, r = sonnet["loinc"], haiku["loinc"].reindex(idx), rerank["loinc"].reindex(idx)

    known = json.loads((RES / "metrics_adjudicate_dev.json").read_text())
    assert abs((s == g).mean() - known["recall_at_1"]) < 1e-9, "Sonnet recall@1 does not match"
    assert abs((r == g).mean() - known["input_recall_at_1"]) < 1e-9, (
        "reranker recall@1 does not match"
    )

    answered = sonnet["outcome"].eq("chosen")
    designs = {
        "accept every LLM answer": answered,
        "accept when Sonnet = Haiku": answered & (s == h),
        "accept when Sonnet = reranker top-1": answered & (s == r),
        "accept when Sonnet = Haiku = reranker top-1": answered & (s == h) & (s == r),
    }
    rows = []
    for name, auto in designs.items():
        routed = ~auto
        rows.append({
            "design": name,
            "n_items": len(idx),
            "auto_accepted": int(auto.sum()),
            "wrong_auto_accepted": int((auto & (s != g)).sum()),
            "precision_auto_accepted": round(float((s[auto] == g[auto]).mean()), 3),
            "routed_to_person": int(routed.sum()),
            "routed_llm_wrong_or_abstained": int((routed & (s != g)).sum()),
            "routed_llm_right": int((routed & (s == g)).sum()),
        })
    out = pd.DataFrame(rows)
    out.to_csv(RES / "checkpoint_routing_dev.tsv", sep="\t", index=False)
    print(f"dev items: {len(idx)}; Sonnet recall@1 {(s == g).mean():.4f} and reranker "
          f"recall@1 {(r == g).mean():.4f} match metrics_adjudicate_dev.json")
    print(out.drop(columns="n_items").to_string(index=False))


if __name__ == "__main__":
    main()
