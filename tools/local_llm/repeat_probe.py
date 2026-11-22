"""Is a local model's answer decided by the request alone? A repeat probe.

`consistency.py` showed that a model asked the same thing in two runs does
not always answer the same, at temperature 0 and seed 0. This asks a few dev
items three times, each pass on a freshly loaded model, with the request
`lablink adjudicate` sends:

  forward   the items in order
  again     the same order once more. The server has seen exactly the same
            requests before every call, so a difference from `forward` means
            the computation itself does not repeat
  reversed  the same items in reverse order. Every call follows another
            request than before, so a difference that `again` does not show
            comes from what the server keeps from earlier requests

    python tools/local_llm/repeat_probe.py MODEL --condition cache-on [--n 12 | --itemids ID ...]

What the server keeps is the server's setting, not this script's. Run the
script once per setting and name the setting with --condition; the settings
go into the environment of ollama.service (a systemd drop-in, like the one
for LLAMA_ARG_CACHE_RAM). With Ollama 0.40.16 and gemma4:12b on 2026-11-21:

  default                      the runner stores the processed beginning of
                               earlier prompts (context checkpoints) and
                               starts later prompts from it: `reversed`
                               differs from `forward`
  LLAMA_ARG_CACHE_PROMPT=0     no effect, the runner's log shows the same
                               reuse and the replies are the same
  LLAMA_ARG_CTX_CHECKPOINTS=0  (with the line above) every call processes its
                               whole prompt and all three passes agree

Check the setting in the runner's log, not here: `journalctl -u ollama` shows
per call how many prompt tokens were processed ("prompt eval time") next to
the prompt's size ("task.n_tokens"). Dev items only, by default the first --n
of the 100-item sample (seed 6854).

Output: RESULTS_DIR/local_repeat_probe_items.tsv, every answer (rows of the
same model and condition are replaced), and RESULTS_DIR/local_repeat_probe.tsv,
per model, condition and pair of passes: on how many items the reply is the
same word for word, and on how many the code is the same.
"""
from __future__ import annotations

import argparse
import time
from itertools import combinations
from pathlib import Path

import pandas as pd

from lablink import adjudicate as adj
from lablink import local_llm
from lablink.cli import _load_items_and_queries, _restrict_items

PASSES = ("forward", "again", "reversed")


def build_jobs(data_dir: Path, results_dir: Path, split: Path, n: int, itemids: list[int] | None):
    """[(itemid, label, prompt, {candidate code: rank})] for the chosen dev items."""
    items, _, gold, queries = _load_items_and_queries(data_dir)
    candidates = pd.read_parquet(results_dir / "candidates_rerank_hybrid.parquet")
    if itemids:
        candidates, _, _ = _restrict_items(items, gold, candidates, split, "dev", None, 0)
        wanted = [int(q) for q in items.index[items["itemid"].isin(itemids)]]
        missing = set(wanted) - set(candidates["query_idx"])
        if missing or len(wanted) != len(itemids):
            raise SystemExit("some --itemids are not dev items with candidates")
    else:
        candidates, _, _ = _restrict_items(items, gold, candidates, split, "dev", 100, 6854)
        wanted = sorted(candidates["query_idx"].unique())[:n]
    names = pd.read_parquet(data_dir / "processed/loinc_catalog.parquet")
    names = names.set_index("loinc")["LONG_COMMON_NAME"]
    shown = candidates[candidates["rank"] <= adj.DEFAULT_TOP_N].sort_values(["query_idx", "rank"])
    jobs = []
    for q in wanted:
        group, row = shown[shown["query_idx"].eq(q)], items.iloc[int(q)]
        codes = group["loinc"].tolist()
        prompt = adj.build_prompt(
            row["label"], row.get("fluid"), row.get("category"), queries[int(q)],
            list(zip(codes, names.loc[codes].tolist(), strict=True)),
        )
        allowed = dict(zip(codes, group["rank"], strict=True))
        jobs.append((int(row["itemid"]), row["label"], prompt, allowed))
    return jobs


def unload(base_url: str, model: str) -> None:
    """Ask Ollama to drop the model and wait until its runner is gone."""
    send = local_llm.http_transport(120)
    send("POST", f"{base_url}/api/generate", {"model": model, "keep_alive": 0})
    for _ in range(60):
        loaded = send("GET", f"{base_url}/api/ps").get("models") or []
        if not any(model in (m.get("name"), m.get("model")) for m in loaded):
            return
        time.sleep(1)
    raise SystemExit(f"{model} is still loaded after a minute")


def summarise(answers: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (model, condition), group in answers.groupby(["model", "condition"], sort=False):
        text = group.pivot(index="itemid", columns="pass", values="text")
        code = group.pivot(index="itemid", columns="pass", values="loinc")
        for a, b in combinations([p for p in PASSES if p in text.columns], 2):
            rows.append({
                "model": model, "condition": condition, "pass_a": a, "pass_b": b,
                "n": len(text), "same_text": int(text[a].eq(text[b]).sum()),
                "same_code": int(code[a].eq(code[b]).sum()),
            })
    return pd.DataFrame(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("model")
    parser.add_argument("--condition", required=True, help="name of the server setting")
    parser.add_argument("--n", type=int, default=12)
    parser.add_argument("--itemids", type=int, nargs="+", default=None)
    parser.add_argument("--base-url", default=local_llm.DEFAULT_BASE_URL)
    parser.add_argument("--results-dir", type=Path, default=Path("results"))
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--split", type=Path, default=Path("tools/evaluation/split.json"))
    args = parser.parse_args()

    jobs = build_jobs(args.data_dir, args.results_dir, args.split, args.n, args.itemids)
    client = local_llm.OllamaClient(args.base_url, schema=adj.ANSWER_SCHEMA, think=False)
    client.check(args.model)
    rows = []
    for name in PASSES:
        unload(args.base_url, args.model)
        order = jobs[::-1] if name == "reversed" else jobs
        for position, (itemid, label, prompt, allowed) in enumerate(order, start=1):
            text, stop_reason, error, _ = adj._ask(client, args.model, "no-think", prompt)
            if error:
                raise SystemExit(f"{name} {itemid}: {error}")
            code, _, outcome, _ = adj._decide(text, stop_reason, allowed)
            rows.append({
                "model": args.model, "condition": args.condition, "pass": name,
                "position": position, "itemid": itemid, "label": label, "loinc": code,
                "outcome": outcome, "text": text,
            })
            print(f"{args.condition} {name}: {position}/{len(order)}", end="\r", flush=True)
        print()
    unload(args.base_url, args.model)

    items_path = args.results_dir / "local_repeat_probe_items.tsv"
    answers = pd.DataFrame(rows)
    if items_path.exists():
        kept = pd.read_csv(items_path, sep="\t", dtype={"loinc": str})
        other = ~(kept["model"].eq(args.model) & kept["condition"].eq(args.condition))
        answers = pd.concat([kept[other], answers], ignore_index=True)
    answers.to_csv(items_path, sep="\t", index=False)
    summary = summarise(answers)
    out = args.results_dir / "local_repeat_probe.tsv"
    summary.to_csv(out, sep="\t", index=False)
    print(summary.to_string(index=False))
    print(f"wrote {out} and {items_path}")


if __name__ == "__main__":
    main()
