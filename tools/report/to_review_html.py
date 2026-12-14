"""The built report as a review page: every open item with a suggested answer to confirm.

    python3 tools/report/to_review_html.py [--report docs/report/build/report.md]
        [--suggestions docs/report/build/open_items.md]
        [--out docs/report/build/review/index.html]

Run tools/report/build_report.py first; it builds both inputs, so the numbers
in the suggestions come from results/ like those of the report. The page
(template: tools/report/review_page.html) shows the report with each open item
highlighted and numbered, and under it a card with the suggested answer: a
reviewer accepts it or writes their own, with an optional note. Answers are
saved in the artifact's database, one document per reviewer
(answers/<reviewer id>), so two reviewers never overwrite each other. An answer
goes to the viewer's browser first and leaves it once the shared save succeeds,
so a reviewer whose account may not save (a view-only share, or signed out) can
still answer, copy the answers as text, and have them sent on a later visit.

Every open item needs a suggestion: a section of open_items.md whose heading is
the item's kind and the first words of its text. The script stops if an item
has none or a suggestion matches no item.
"""
from __future__ import annotations

import argparse
import html
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import to_docx  # noqa: E402  (same folder: the inline markdown parser)

HERE = Path(__file__).resolve().parent
KIND_RE = "PENDING|DECIDE|ISABEL|CHECK|CITE|DRAFT"
MARK = re.compile(rf"\*\*\[({KIND_RE}):\s*(.*?)\]\*\*|\[({KIND_RE}):\s*(.*?)\]")


def norm(s: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"[`*]", "", s)).strip().lower()


def inline(text: str) -> str:
    """Markdown inline text (no markers) as HTML."""
    out = []
    for piece, fmt in to_docx.runs(text):
        h = html.escape(piece, quote=False)
        if fmt.get("code"):
            h = f"<code>{h}</code>"
        if fmt.get("i"):
            h = f"<i>{h}</i>"
        if fmt.get("b"):
            h = f"<b>{h}</b>"
        out.append(h)
    return "".join(out)


class Report:
    """Walks the built markdown, numbering the open items as it renders them."""

    def __init__(self) -> None:
        self.items: list[dict] = []
        self.section = "Title"

    def text(self, text: str) -> tuple[str, list[int]]:
        """Inline text with its markers as numbered highlights; returns the item numbers."""
        out, found, pos = [], [], 0
        for m in MARK.finditer(text):
            out.append(inline(text[pos:m.start()]))
            kind, body = (m.group(1), m.group(2)) if m.group(1) else (m.group(3), m.group(4))
            n = len(self.items) + 1
            self.items.append({"n": n, "kind": kind, "section": self.section,
                               "text": body.strip(), "question": inline(body.strip())})
            found.append(n)
            out.append(f'<mark class="mk k-{kind.lower()}" id="item-{n}">'
                       f'<a class="mk-n" href="#card-{n}" aria-label="Open item {n}">{n}</a>'
                       f"{inline(body.strip())}</mark>")
            pos = m.end()
        out.append(inline(text[pos:]))
        return "".join(out), found

    @staticmethod
    def cards(found: list[int]) -> str:
        ids = ",".join(map(str, found))
        return f'<div class="cards" data-items="{ids}"></div>' if found else ""

    def render(self, md: str) -> str:
        md = re.sub(r"<!--.*?-->\n?", "", md, flags=re.S)
        lines, i, body, para = md.splitlines(), 0, [], []
        front = True

        def flush() -> None:
            if para:
                t = " ".join(s.strip() for s in para)
                h, found = self.text(t)
                caption = t.startswith("*") and t.endswith("*") and not t.startswith("**")
                cls = ' class="cap"' if caption else ' class="front"' if front else ""
                body.append(f"<p{cls}>{h}</p>{self.cards(found)}")
                para.clear()

        while i < len(lines):
            line = lines[i]
            if not line.strip():
                flush()
                i += 1
                continue
            head = re.match(r"^(#{1,3})\s+(.*)$", line)
            if head:
                flush()
                level, t = len(head.group(1)), head.group(2).strip()
                if level == 1:
                    body.append(f'<h1 class="doc-title">{inline(t)}</h1>')
                else:
                    front = False
                    self.section = t
                    anchor = re.sub(r"[^a-z0-9]+", "-", t.lower()).strip("-")
                    body.append(f'<h{level} id="s-{anchor}">{inline(t)}</h{level}>')
                i += 1
                continue
            if line.lstrip().startswith("|"):
                flush()
                block = []
                while i < len(lines) and lines[i].lstrip().startswith("|"):
                    block.append(lines[i])
                    i += 1
                rows = [to_docx.split_row(r) for r in block
                        if not re.match(r"^\s*\|[\s|:-]+\|\s*$", r)]
                found_all: list[int] = []
                head_html = "".join(f"<th>{self.text(c)[0]}</th>" for c in rows[0])
                body_rows = []
                for r in rows[1:]:
                    cells = []
                    for c in r:
                        h, found = self.text(c)
                        found_all += found
                        num = to_docx.NUMERIC.match(c.strip())
                        cells.append(f'<td{" class=num" if num else ""}>{h}</td>')
                    body_rows.append("<tr>" + "".join(cells) + "</tr>")
                body.append(f'<div class="scroll"><table><thead><tr>{head_html}</tr></thead>'
                            f'<tbody>{"".join(body_rows)}</tbody></table></div>'
                            f"{self.cards(found_all)}")
                continue
            numbered = re.match(r"^\s*\d+\.\s+(.*)$", line)
            bullet = re.match(r"^\s*[-*]\s+(.*)$", line)
            if numbered or bullet:
                flush()
                pattern = r"^\s*\d+\.\s+(.*)$" if numbered else r"^\s*[-*]\s+(.*)$"
                tag = "ol" if numbered else "ul"
                items = []
                while i < len(lines) and re.match(pattern, lines[i]):
                    t = re.match(pattern, lines[i]).group(1)
                    i += 1
                    h, found = self.text(t)
                    items.append(f"<li>{h}{self.cards(found)}</li>")
                body.append(f"<{tag}>{''.join(items)}</{tag}>")
                continue
            para.append(line)
            i += 1
        flush()
        return "\n".join(body)


def suggestions(md: str) -> list[dict]:
    md = re.sub(r"<!--.*?-->\n?", "", md, flags=re.S)
    out = []
    for part in re.split(r"^## ", md, flags=re.M)[1:]:
        head, _, rest = part.partition("\n")
        kind, _, prefix = head.partition(":")
        paras = [p.strip().replace("\n", " ") for p in rest.strip().split("\n\n") if p.strip()]
        why = [p[4:].strip() for p in paras if p.startswith("Why:")]
        answer = [p for p in paras if not p.startswith("Why:")]
        out.append({"kind": kind.strip(), "prefix": norm(prefix), "head": head.strip(),
                    "answer": answer, "why": why})
    return out


def attach(items: list[dict], sugg: list[dict]) -> None:
    used = set()
    for it in items:
        match = next((k for k, s in enumerate(sugg) if k not in used and s["kind"] == it["kind"]
                      and norm(it["text"]).startswith(s["prefix"])), None)
        if match is None:
            raise SystemExit(f"no suggestion for item {it['n']}: [{it['kind']}: {it['text'][:70]}]")
        used.add(match)
        s = sugg[match]
        slug = re.sub(r"[^a-z0-9]+", "-", s["prefix"])[:48].strip("-")
        it["key"] = f"{it['kind'].lower()}-{slug}"
        it["suggestion"] = "".join(f"<p>{inline(p)}</p>" for p in s["answer"])
        it["why"] = " ".join(inline(p) for p in s["why"])
        it["suggestion_text"] = re.sub(r"[`*]", "", " ".join(s["answer"]))
    unused = [sugg[k]["head"] for k in range(len(sugg)) if k not in used]
    if unused:
        raise SystemExit("suggestions that match no open item: " + "; ".join(unused))
    keys = [it["key"] for it in items]
    if len(set(keys)) != len(keys):
        raise SystemExit("two open items share a key; lengthen their suggestion headings")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--report", type=Path, default=Path("docs/report/build/report.md"))
    parser.add_argument("--suggestions", type=Path,
                        default=Path("docs/report/build/open_items.md"))
    parser.add_argument("--template", type=Path, default=HERE / "review_page.html")
    parser.add_argument("--out", type=Path, default=Path("docs/report/build/review/index.html"))
    args = parser.parse_args()

    report = Report()
    body = report.render(args.report.read_text(encoding="utf-8"))
    sugg = suggestions(args.suggestions.read_text(encoding="utf-8"))
    if any("PENDING-REFERENCE-CHECK" in " ".join(s["answer"]) for s in sugg):
        raise SystemExit("a suggestion still says PENDING-REFERENCE-CHECK")
    attach(report.items, sugg)
    data = json.dumps(report.items, ensure_ascii=False).replace("<", "\\u003c")
    page = args.template.read_text(encoding="utf-8")
    page = page.replace("<!--REPORT-->", body).replace("/*ITEMS*/[]", data)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(page, encoding="utf-8")
    kinds: dict[str, int] = {}
    for it in report.items:
        kinds[it["kind"]] = kinds.get(it["kind"], 0) + 1
    print(f"wrote {args.out}: {len(report.items)} open items "
          f"({', '.join(f'{k} {v}' for k, v in sorted(kinds.items()))})")


if __name__ == "__main__":
    main()
