"""A local page to review the label-dictionary proposals and save the decisions.

`lablink dictionary-review` serves one page on 127.0.0.1 over the TSVs that
tools/dictionary/build_proposals.py writes (abbreviations.tsv, synonyms.tsv,
not_synonyms.tsv) and, when present, the specimen_defaults.tsv that
tools/loinc_families/specimen_exceptions.py writes (which specimen to assume
for an analyte when nothing states one). Each decision (accept, reject, an
edited meaning, a relation or a specimen default, with an optional note) is
saved at once to the decisions file, and approved.tsv in the folder is
rewritten with every approved entry: the file retrieval reads. The proposals
quote LOINC text, so the server answers localhost only and the page loads
nothing from outside.

The decisions file holds no LOINC text beyond analyte names (keys are label
words, analyte names and analyte pairs; values are the reviewer's own words),
so it is committed (tools/dictionary/decisions.json); the proposals and
approved.tsv are rebuilt from the LOINC release and stay out of git.
"""
from __future__ import annotations

import json
import math
import os
import sys
import tempfile
import threading
from datetime import UTC, datetime
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlparse

import pandas as pd

HOST = "127.0.0.1"
PAGE = Path(__file__).with_name("dictionary_review.html")
MAX_BODY = 256 * 1024
TABLES = {  # table -> (file, key column(s))
    "abbreviations": ("abbreviations.tsv", ("token",)),
    "synonyms": ("synonyms.tsv", ("phrase",)),
    "guards": ("not_synonyms.tsv", ("base", "not")),
    "specimens": ("specimen_defaults.tsv", ("analyte",)),
}
OPTIONAL = {"specimens"}  # an older folder without the file still opens
DECISIONS = {  # per table; "undecided" clears a decision
    "abbreviations": ("accept", "reject", "edit", "undecided"),
    "synonyms": ("accept", "reject", "edit", "undecided"),
    # how the code's analyte relates to the label's; accept/reject are earlier two-way answers
    "guards": ("different", "narrower", "broader", "same", "undecided"),
    # the specimen to assume when neither label nor fluid states one; value = usual specimens
    "specimens": ("blood", "split", "not blood", "undecided"),
}
GUARD_KIND = {"different": "not a synonym", "narrower": "narrower analyte",
              "broader": "broader analyte", "same": "synonym",
              "accept": "not a synonym"}  # an earlier ✓ meant "different"
APPROVED_COLUMNS = ["kind", "term", "meaning", "other", "extra", "decision", "source", "note",
                    "decided_at"]


def row_key(table: str, row: dict) -> str:
    return " ≠ ".join(str(row[c]) for c in TABLES[table][1])


def _clean(value):
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return ""
    return value.item() if hasattr(value, "item") else value


class DictionaryReview:
    """The proposals of one folder and the decisions taken on them."""

    def __init__(self, folder: Path, decisions_path: Path | None = None) -> None:
        self.folder = Path(folder)
        self.tables: dict[str, list[dict]] = {}
        for table, (fname, _) in TABLES.items():
            path = self.folder / fname
            if not path.exists() and table in OPTIONAL:
                self.tables[table] = []
                continue
            if not path.exists():
                raise FileNotFoundError(f"{path} is missing; run tools/dictionary/"
                                        "build_proposals.py first")
            df = pd.read_csv(path, sep="\t", dtype=str, keep_default_na=False)
            rows = [{k: _clean(v) for k, v in r.items()} for r in df.to_dict("records")]
            for r in rows:
                r["key"] = row_key(table, r)
            self.tables[table] = rows
        self.decisions_path = Path(decisions_path or self.folder / "decisions.json")
        self.approved_path = self.folder / "approved.tsv"
        self._lock = threading.Lock()
        self.decisions: dict[str, dict[str, dict]] = {t: {} for t in TABLES}
        if self.decisions_path.exists():
            saved = json.loads(self.decisions_path.read_text()).get("decisions", {})
            for t in TABLES:
                self.decisions[t] = dict(saved.get(t, {}))

    def snapshot(self) -> dict:
        return {"folder": str(self.folder), "tables": self.tables,
                "decisions": self.decisions, "saved_to": str(self.decisions_path),
                "approved": str(self.approved_path)}

    def decide(self, table: str, keys: list[str], decision: str, value: str = "",
               note: str = "") -> dict:
        """Record one decision for each key; 'undecided' clears it. Saves at once."""
        if table not in TABLES:
            raise ValueError(f"unknown table {table!r}")
        if decision not in DECISIONS[table]:
            raise ValueError(f"a {table} decision is one of {DECISIONS[table]}")
        known = {r["key"] for r in self.tables[table]}
        unknown = [k for k in keys if k not in known]
        if unknown:
            raise KeyError(f"not in {table}: {unknown[:3]}")
        if decision == "edit" and not str(value).strip():
            raise ValueError("an edit needs the corrected meaning")
        now = datetime.now(UTC).isoformat(timespec="seconds")
        with self._lock:
            for k in keys:
                if decision == "undecided":
                    self.decisions[table].pop(k, None)
                else:
                    self.decisions[table][k] = {"decision": decision,
                                                "value": str(value).strip(),
                                                "note": str(note).strip(), "decided_at": now}
            self._save()
        return {"saved": len(keys), "at": now, "decisions": {k: self.decisions[table].get(k)
                                                             for k in keys}}

    def approved(self) -> pd.DataFrame:
        """Every accepted or edited entry, in the form retrieval will read."""
        rows = []
        for table, entries in self.tables.items():
            for r in entries:
                d = self.decisions[table].get(r["key"])
                if not d:
                    continue
                if table == "specimens":
                    usual = "" if d["decision"] == "blood" else (d["value"]
                                                                 or r.get("usual_non_blood", ""))
                    rows.append({"kind": "specimen default", "term": r["analyte"],
                                 "meaning": d["decision"], "other": usual, "extra": ""})
                    rows[-1].update({"decision": d["decision"],
                                     "source": f"LOINC usage: {r.get('default', '')}",
                                     "note": d["note"], "decided_at": d["decided_at"]})
                    continue
                if table == "guards":
                    if d["decision"] not in GUARD_KIND:
                        continue  # an earlier ✗: no relation chosen yet
                    rows.append({"kind": GUARD_KIND[d["decision"]], "term": r["base"],
                                 "meaning": "", "other": r["not"], "extra": r.get("extra", "")})
                    rows[-1].update({"decision": d["decision"], "source": r.get("source", ""),
                                     "note": d["note"], "decided_at": d["decided_at"]})
                    continue
                if d["decision"] not in ("accept", "edit"):
                    continue
                meaning = d["value"] if d["decision"] == "edit" else r.get("proposal", "")
                if table == "synonyms":
                    rows.append({"kind": "synonym", "term": r["phrase"], "meaning": meaning,
                                 "other": "", "extra": ""})
                else:
                    kind = r.get("kind", "")
                    if kind in ("unresolved", "ambiguous", "see synonyms"):
                        kind = "abbreviation"
                    rows.append({"kind": kind, "term": r["token"], "meaning": meaning,
                                 "other": "", "extra": ""})
                rows[-1].update({"decision": d["decision"], "source": r.get("source", ""),
                                 "note": d["note"], "decided_at": d["decided_at"]})
        return pd.DataFrame(rows, columns=APPROVED_COLUMNS)

    def unmatched(self) -> dict[str, int]:
        """Per table, decisions whose proposal is not in the folder (they are left out of
        approved.tsv): a sign that the proposals were rebuilt from other inputs."""
        out = {}
        for table, entries in self.tables.items():
            keys = {r["key"] for r in entries}
            n = sum(k not in keys for k in self.decisions[table])
            if n:
                out[table] = n
        return out

    def write_approved(self) -> pd.DataFrame:
        """Rewrite approved.tsv from the proposals and the decisions file, which is left as
        it is."""
        table = self.approved()
        _atomic_write(self.approved_path, table.to_csv(sep="\t", index=False))
        return table

    def _save(self) -> None:
        doc = {"version": 1, "updated_at": datetime.now(UTC).isoformat(timespec="seconds"),
               "decisions": self.decisions}
        _atomic_write(self.decisions_path, json.dumps(doc, indent=2, ensure_ascii=False) + "\n")
        _atomic_write(self.approved_path, self.approved().to_csv(sep="\t", index=False))


def _atomic_write(path: Path, text: str) -> None:
    """Write via a temporary file and a rename, so a crash never leaves half a file."""
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(text)
        os.replace(tmp, path)
    except BaseException:
        Path(tmp).unlink(missing_ok=True)
        raise


def make_handler(review: DictionaryReview, port: int) -> type[BaseHTTPRequestHandler]:
    allowed_hosts = {f"{HOST}:{port}", f"localhost:{port}"}

    class Handler(BaseHTTPRequestHandler):
        server_version = "lablink-dictionary-review"

        def log_message(self, fmt, *args):
            pass

        def _send(self, status: int, body: bytes, ctype: str) -> None:
            self.send_response(status)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("Content-Security-Policy",
                             "default-src 'self'; style-src 'self' 'unsafe-inline'; "
                             "script-src 'self' 'unsafe-inline'; connect-src 'self'")
            self.end_headers()
            self.wfile.write(body)

        def _json(self, status: int, obj) -> None:
            self._send(status, json.dumps(obj, ensure_ascii=False).encode("utf-8"),
                       "application/json; charset=utf-8")

        def _host_ok(self) -> bool:
            if self.headers.get("Host", "") in allowed_hosts:
                return True
            self._json(HTTPStatus.FORBIDDEN, {"error": "this server answers localhost only"})
            return False

        def do_GET(self) -> None:  # noqa: N802 (http.server's name)
            if not self._host_ok():
                return
            path = urlparse(self.path).path
            if path == "/":
                self._send(HTTPStatus.OK, PAGE.read_bytes(), "text/html; charset=utf-8")
            elif path == "/api/data":
                self._json(HTTPStatus.OK, review.snapshot())
            else:
                self._json(HTTPStatus.NOT_FOUND, {"error": f"no such page {path}"})

        def do_POST(self) -> None:  # noqa: N802
            if not self._host_ok():
                return
            if urlparse(self.path).path != "/api/decide":
                self._json(HTTPStatus.NOT_FOUND, {"error": "no such action"})
                return
            if not self.headers.get("Content-Type", "").startswith("application/json"):
                self._json(HTTPStatus.UNSUPPORTED_MEDIA_TYPE, {"error": "send JSON"})
                return
            length = int(self.headers.get("Content-Length") or 0)
            if length > MAX_BODY:
                self._json(HTTPStatus.REQUEST_ENTITY_TOO_LARGE, {"error": "request too large"})
                return
            try:
                body = json.loads(self.rfile.read(length) or b"{}")
                keys = body.get("keys") or []
                if not isinstance(keys, list):
                    raise ValueError("keys must be a list")
                self._json(HTTPStatus.OK, review.decide(
                    str(body.get("table", "")), [str(k) for k in keys],
                    str(body.get("decision", "")), str(body.get("value", "")),
                    str(body.get("note", ""))))
            except KeyError as exc:
                self._json(HTTPStatus.NOT_FOUND, {"error": str(exc.args[0] if exc.args else exc)})
            except ValueError as exc:
                self._json(HTTPStatus.BAD_REQUEST, {"error": str(exc)})
            except Exception as exc:  # report, keep serving
                print(f"dictionary-review: {type(exc).__name__}: {exc}", file=sys.stderr)
                self._json(HTTPStatus.INTERNAL_SERVER_ERROR,
                           {"error": f"{type(exc).__name__}: {exc}"})

    return Handler


def make_server(review: DictionaryReview, port: int) -> ThreadingHTTPServer:
    server = ThreadingHTTPServer((HOST, port), make_handler(review, port))
    if port == 0:
        server.RequestHandlerClass = make_handler(review, server.server_address[1])
    return server
