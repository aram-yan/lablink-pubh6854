"""Score (query, candidate text) pairs with a cross-encoder. Runs inside the Lima VM
(lablink-llm, venv ~/xenc with CPU torch and sentence-transformers); copy it and the
pairs file in with `limactl copy`, and the scores back out the same way.

usage: python score_pairs.py MODEL pairs.tsv scores.tsv
"""
import csv
import sys
import time

from sentence_transformers import CrossEncoder

model_name, src, dst = sys.argv[1:4]
csv.field_size_limit(10**7)
with open(src, newline="") as fh:
    rows = list(csv.DictReader(fh, delimiter="\t"))
model = CrossEncoder(model_name)
start = time.time()
scores = model.predict([(r["query"], r["text"]) for r in rows], batch_size=64,
                       show_progress_bar=False)
with open(dst, "w", newline="") as fh:
    w = csv.writer(fh, delimiter="\t")
    w.writerow(["query_idx", "loinc", "score"])
    for r, s in zip(rows, scores, strict=True):
        w.writerow([r["query_idx"], r["loinc"], f"{float(s):.6f}"])
print(f"{model_name}: {len(rows)} pairs in {time.time() - start:.0f}s", flush=True)
