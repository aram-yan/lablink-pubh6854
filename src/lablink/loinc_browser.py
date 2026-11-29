"""A local page to browse LOINC families: a code, its umbrellas, its near-equivalents.

`lablink loinc-browser` reads the LOINC release once (LoincIndex) and serves
one page plus a small JSON API. The page shows LOINC content, so the server
listens on 127.0.0.1 only, answers only requests addressed to that host,
and the page loads nothing from the internet. Standard library only.
"""
from __future__ import annotations

import json
import sys
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

from lablink.loinc_index import LIVE, LoincIndex

HOST = "127.0.0.1"
PAGE = Path(__file__).with_name("loinc_browser.html")
# codes to start from, each showing one kind of family (checked against 2.83)
EXAMPLES = [
    ("2345-7", "glucose, serum or plasma: several specimens, mass vs moles"),
    ("32293-3", "albumin 'in Specimen': an unspecified-specimen umbrella"),
    ("2339-0", "glucose in blood: covers arterial, venous, capillary blood"),
    ("108002-7", "a collating {Measurement} term"),
    ("777-3", "platelets by automated count vs the method-less code"),
    ("13668-9", "a code with a MapTo replacement"),
]


def _flag(params: dict, name: str, default: bool) -> bool:
    value = params.get(name, [None])[0]
    return default if value is None else value not in ("0", "false", "no", "off")


def make_handler(index: LoincIndex, release: str, port: int) -> type[BaseHTTPRequestHandler]:
    allowed_hosts = {f"{HOST}:{port}", f"localhost:{port}"}
    meta = {
        "release": release,
        "codes": len(index.recs),
        "live": len(index.live),
        "live_lab": sum(1 for c in index.live if index.recs[c]["CLASSTYPE"] == "1"),
        "live_statuses": list(LIVE),
        "examples": [{"code": c, "note": n} for c, n in EXAMPLES if c in index.recs],
    }

    class Handler(BaseHTTPRequestHandler):
        server_version = "lablink-loinc-browser"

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
            self._send(status, json.dumps(obj).encode("utf-8"), "application/json; charset=utf-8")

        def do_GET(self) -> None:  # noqa: N802 (http.server's name)
            if self.headers.get("Host", "") not in allowed_hosts:
                self._json(HTTPStatus.FORBIDDEN, {"error": "this server answers localhost only"})
                return
            url = urlparse(self.path)
            params = parse_qs(url.query)
            try:
                if url.path == "/":
                    self._send(HTTPStatus.OK, PAGE.read_bytes(), "text/html; charset=utf-8")
                elif url.path == "/api/meta":
                    self._json(HTTPStatus.OK, meta)
                elif url.path == "/api/search":
                    self._json(HTTPStatus.OK, index.search(
                        params.get("q", [""])[0][:200], limit=60,
                        lab_only=_flag(params, "lab", True),
                        include_deprecated=_flag(params, "deprecated", False)))
                elif url.path == "/api/code":
                    code = params.get("code", [""])[0].strip().upper()
                    self._json(HTTPStatus.OK, index.neighbourhood(
                        code, curated=_flag(params, "curated", True)))
                else:
                    self._json(HTTPStatus.NOT_FOUND, {"error": f"no such page {url.path}"})
            except KeyError as exc:
                self._json(HTTPStatus.NOT_FOUND, {"error": str(exc.args[0] if exc.args else exc)})
            except Exception as exc:  # report, keep serving
                print(f"loinc-browser: {type(exc).__name__}: {exc}", file=sys.stderr)
                self._json(HTTPStatus.INTERNAL_SERVER_ERROR,
                           {"error": f"{type(exc).__name__}: {exc}"})

    return Handler


def make_server(index: LoincIndex, release: str, port: int) -> ThreadingHTTPServer:
    """A server on 127.0.0.1:*port* (0 picks a free port)."""
    server = ThreadingHTTPServer((HOST, port), make_handler(index, release, port))
    if port == 0:
        server.RequestHandlerClass = make_handler(index, release, server.server_address[1])
    return server
