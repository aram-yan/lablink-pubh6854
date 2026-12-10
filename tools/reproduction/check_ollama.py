"""Check an Ollama server before a long LLM run: reachable, the model pulled, its version.

Exits 2 with what to do when the server cannot be reached or lacks the model, so a
run of several hours does not fail at its first call. Prints a note when the model
or the Ollama version differs from those of the reported runs.

    python tools/reproduction/check_ollama.py http://127.0.0.1:11434 gemma4:31b
"""
from __future__ import annotations

import json
import sys
import urllib.request

REPORTED_MODEL = "gemma4:31b"
REPORTED_OLLAMA = "0.40.16"  # the `ollama_version` in the saved run records


def _get(url: str) -> dict:
    with urllib.request.urlopen(url, timeout=10) as response:
        return json.load(response)


def main() -> None:
    if len(sys.argv) != 3:
        raise SystemExit(__doc__.strip().splitlines()[-1].strip())
    url, model = sys.argv[1].rstrip("/"), sys.argv[2]
    try:
        tags = _get(f"{url}/api/tags")
    except OSError as err:
        print(f"no Ollama server at {url} ({err}). Start one (README, \"Your LOINC and your "
              "GPU\") or point OLLAMA_URL at it.", file=sys.stderr)
        sys.exit(2)
    pulled = {m.get(k) for m in tags.get("models", []) for k in ("name", "model")}
    if model not in pulled and f"{model}:latest" not in pulled:
        print(f"{model} is not pulled on {url}: run  ollama pull {model}  there "
              f"(pulled: {', '.join(sorted(p for p in pulled if p)) or 'none'})", file=sys.stderr)
        sys.exit(2)
    try:
        version = _get(f"{url}/api/version").get("version", "unknown")
    except OSError:
        version = "unknown"
    print(f"Ollama {version} at {url}, model {model}")
    if model != REPORTED_MODEL:
        print(f"NOTE: the reported runs used {REPORTED_MODEL}; {model} answers another question.")
    if version != REPORTED_OLLAMA:
        print(f"NOTE: the reported runs used Ollama {REPORTED_OLLAMA}; another version can "
              "change answers slightly.")


if __name__ == "__main__":
    main()
