"""Turn the built report (docs/report/build/report.md) into a Word file.

    python3 tools/report/to_docx.py [--source docs/report/build/report.md]
                                    [--out docs/report/build/LabLink_report.docx]

Run tools/report/build_report.py first: this script fills no numbers, it only
lays out what the build wrote. Standard library only (a .docx is zipped XML),
so it needs neither pandoc nor python-docx.

The markers of the source are highlighted so the open parts stand out:
yellow for what is not decided or not done yet (PENDING, DECIDE, ISABEL,
DRAFT), turquoise for what is written but must be verified (CHECK, CITE). A
legend with the count of each kind goes before the abstract, and an appendix
lists every open item in order with its section, then the results files the
numbers were read from.

Handles the markdown the report uses: headings, paragraphs, numbered and
bulleted lists, pipe tables, bold, italics and code spans.
"""
from __future__ import annotations

import argparse
import re
import zipfile
from datetime import UTC, datetime
from pathlib import Path
from xml.sax.saxutils import escape

KINDS = {  # kind: (highlight colour, meaning)
    "PENDING": ("yellow", "result or step not in yet"),
    "DECIDE": ("yellow", "team decision not made yet"),
    "ISABEL": ("yellow", "Isabel writes or confirms"),
    "DRAFT": ("yellow", "point still to be written out"),
    "CHECK": ("cyan", "written, to verify before submission"),
    "CITE": ("cyan", "reference to add or verify"),
}
MARKER = re.compile(r"\*\*\[(PENDING|DECIDE|ISABEL|CHECK|CITE|DRAFT):\s*(.*?)\]\*\*"
                    r"|\[(PENDING|DECIDE|ISABEL|CHECK|CITE|DRAFT):\s*(.*?)\]")
INLINE = re.compile(
    r"(?P<marker>\*\*\[(?:PENDING|DECIDE|ISABEL|CHECK|CITE|DRAFT)(?::.*?)?\]\*\*"
    r"|\[(?:PENDING|DECIDE|ISABEL|CHECK|CITE|DRAFT):.*?\])"
    r"|(?P<code>`[^`]+`)"
    r"|(?P<bold>\*\*.+?\*\*)"
    r"|(?P<ital>(?<![\w*])\*[^*\s](?:[^*]*?[^*\s])?\*(?![\w*]))"
)
NUMERIC = re.compile(r"^[<>–-]?\s*[\d.,%–-]+$|^–$")
TEXT_WIDTH = 9360  # US Letter, one-inch margins, in twentieths of a point
W_NS = "http://schemas.openxmlformats.org/wordprocessingml/2006/main"
R_NS = "http://schemas.openxmlformats.org/officeDocument/2006/relationships"


# ---- inline text -> runs

def runs(text: str, fmt: dict | None = None) -> list[tuple[str, dict]]:
    """Split markdown inline text into (text, format) pieces."""
    fmt = dict(fmt or {})
    out: list[tuple[str, dict]] = []
    pos = 0
    for m in INLINE.finditer(text):
        if m.start() > pos:
            out.append((text[pos:m.start()], fmt))
        token = m.group(0)
        if m.group("marker"):
            inner = token.strip("*")[1:-1]          # KIND: text
            kind, colon, rest = inner.partition(":")
            mark = dict(fmt, highlight=KINDS[kind][0])
            if not colon:                            # [KIND] alone: a label
                out.append((f"[{kind}]", dict(mark, b=True)))
            else:
                out.append((f"[{kind}:", dict(mark, b=True)))
                out += runs(" " + rest.strip() + "]", mark)
        elif m.group("code"):
            out.append((token[1:-1], dict(fmt, code=True)))
        elif m.group("bold"):
            out += runs(token[2:-2], dict(fmt, b=True))
        else:
            out += runs(token[1:-1], dict(fmt, i=True))
        pos = m.end()
    if pos < len(text):
        out.append((text[pos:], fmt))
    return out


def run_xml(text: str, fmt: dict) -> str:
    props = []
    if fmt.get("code"):
        props.append('<w:rStyle w:val="CodeChar"/>')
    if fmt.get("b"):
        props.append("<w:b/><w:bCs/>")
    if fmt.get("i"):
        props.append("<w:i/><w:iCs/>")
    if fmt.get("sz"):
        props.append(f'<w:sz w:val="{fmt["sz"]}"/><w:szCs w:val="{fmt["sz"]}"/>')
    if fmt.get("highlight"):  # shading too, for viewers that ignore Word's highlight
        fill = {"yellow": "FFFF00", "cyan": "00FFFF"}[fmt["highlight"]]
        props.append(f'<w:highlight w:val="{fmt["highlight"]}"/>'
                     f'<w:shd w:val="clear" w:color="auto" w:fill="{fill}"/>')
    rpr = f"<w:rPr>{''.join(props)}</w:rPr>" if props else ""
    return f'<w:r>{rpr}<w:t xml:space="preserve">{escape(text)}</w:t></w:r>'


def para(text: str = "", style: str | None = None, fmt: dict | None = None, *,
         jc: str | None = None, num: int | None = None, keep_next: bool = False,
         after: int | None = None) -> str:
    ppr = []
    if style:
        ppr.append(f'<w:pStyle w:val="{style}"/>')
    if keep_next:
        ppr.append("<w:keepNext/>")
    if num is not None:
        ppr.append(f'<w:numPr><w:ilvl w:val="0"/><w:numId w:val="{num}"/></w:numPr>')
    if after is not None:
        ppr.append(f'<w:spacing w:after="{after}"/>')
    if jc:
        ppr.append(f'<w:jc w:val="{jc}"/>')
    body = "".join(run_xml(t, f) for t, f in runs(text, fmt) if t)
    return f"<w:p><w:pPr>{''.join(ppr)}</w:pPr>{body}</w:p>"


# ---- tables

def table(rows: list[list[str]], *, header: bool = True, widths: list[int] | None = None) -> str:
    ncol = max(len(r) for r in rows)
    rows = [r + [""] * (ncol - len(r)) for r in rows]
    size = 17 if ncol >= 7 else 18 if ncol >= 5 else 20
    if widths is None:
        widths = column_widths(rows, size)
    border = "".join(f'<w:{side} w:val="single" w:sz="4" w:space="0" w:color="A6A6A6"/>'
                     for side in ("top", "left", "bottom", "right", "insideH", "insideV"))
    xml = [f'<w:tbl><w:tblPr><w:tblW w:w="{TEXT_WIDTH}" w:type="dxa"/>'
           f"<w:tblBorders>{border}</w:tblBorders><w:tblLayout w:type=\"fixed\"/>"
           '<w:tblCellMar><w:left w:w="80" w:type="dxa"/><w:right w:w="80" w:type="dxa"/>'
           "</w:tblCellMar></w:tblPr><w:tblGrid>"]
    xml += [f'<w:gridCol w:w="{w}"/>' for w in widths]
    xml.append("</w:tblGrid>")
    for i, row in enumerate(rows):
        head = header and i == 0
        trpr = "<w:trPr><w:cantSplit/><w:tblHeader/></w:trPr>" if head else \
            "<w:trPr><w:cantSplit/></w:trPr>"
        xml.append(f"<w:tr>{trpr}")
        for c, cell in enumerate(row):
            shade = '<w:shd w:val="clear" w:color="auto" w:fill="E8EBF0"/>' if head else ""
            jc = "right" if (not head and c > 0 and NUMERIC.match(cell.strip())) else None
            fmt = {"sz": size, "b": True} if head else {"sz": size}
            xml.append(f'<w:tc><w:tcPr><w:tcW w:w="{widths[c]}" w:type="dxa"/>{shade}</w:tcPr>'
                       f"{para(cell.strip(), 'TableText', fmt, jc=jc)}</w:tc>")
        xml.append("</w:tr>")
    xml.append("</w:tbl>")
    return "".join(xml)


def column_widths(rows: list[list[str]], size: int) -> list[int]:
    """Each column at least as wide as its longest word (header included), the rest of the
    text width shared by how much text the column holds."""
    char, pad = size * 5, 200          # rough width of a character at this size, cell margins

    def plain(s: str) -> str:
        return re.sub(r"[*`]", "", s)

    ncol = len(rows[0])
    longest_word = [max(len(w) for r in rows for w in plain(r[c]).split() or [""])
                    for c in range(ncol)]
    floor = [(min(w, 18) + 1) * char + pad for w in longest_word]
    natural = [min(40, max(len(plain(r[c])) for r in rows)) * char + pad for c in range(ncol)]
    if sum(floor) >= TEXT_WIDTH:
        widths = [int(TEXT_WIDTH * f / sum(floor)) for f in floor]
    else:
        extra = [max(0, n - f) for n, f in zip(natural, floor, strict=True)]
        spare = TEXT_WIDTH - sum(floor)
        widths = [f + (int(spare * e / sum(extra)) if sum(extra) else spare // ncol)
                  for f, e in zip(floor, extra, strict=True)]
    widths[-1] += TEXT_WIDTH - sum(widths)
    return widths


def split_row(line: str) -> list[str]:
    return [c.strip() for c in line.strip().strip("|").split("|")]


# ---- blocks

def convert(md: str) -> tuple[str, list[int], list[tuple[str, str, str]], list[str]]:
    """Body XML, the numbered lists' ids, the open items (section, kind, text), the sources."""
    sources: list[str] = []
    stamp = re.search(r"<!--.*?-->", md, re.S)
    if stamp:
        found = re.search(r"Read: (.*?)\s*-->", stamp.group(0), re.S)
        sources = [s.strip() for s in found.group(1).split(",")] if found else []
    md = re.sub(r"<!--.*?-->\n?", "", md, flags=re.S)

    counts = {k: 0 for k in KINDS}
    items: list[tuple[str, str, str]] = []
    body: list[str] = []
    lists: list[int] = []      # numbering ids of the numbered lists, in order
    section = "Title"
    front = True               # before the abstract: centred
    lines = md.splitlines()
    i = 0
    paragraph: list[str] = []

    def collect(text: str) -> None:
        for m in MARKER.finditer(text):
            kind = m.group(1) or m.group(3)
            counts[kind] += 1
            items.append((section, kind, (m.group(2) or m.group(4)).strip()))

    def flush() -> None:
        if paragraph:
            text = " ".join(s.strip() for s in paragraph)
            collect(text)
            caption = text.startswith("*") and text.endswith("*") and not text.startswith("**")
            body.append(para(text, "Caption" if caption else None, jc="center" if front else None))
            paragraph.clear()

    legend_at = None
    while i < len(lines):
        line = lines[i]
        if not line.strip():
            flush()
            i += 1
            continue
        heading = re.match(r"^(#{1,3})\s+(.*)$", line)
        if heading:
            flush()
            level, text = len(heading.group(1)), heading.group(2).strip()
            if level == 1:
                body.append(para(text, "Title"))
            else:
                if level == 2 and front:
                    front = False
                    legend_at = len(body)
                section = text
                body.append(para(text, "Heading1" if level == 2 else "Heading2"))
            i += 1
            continue
        if line.lstrip().startswith("|"):
            flush()
            block = []
            while i < len(lines) and lines[i].lstrip().startswith("|"):
                block.append(lines[i])
                i += 1
            rows = [split_row(r) for r in block if not re.match(r"^\s*\|[\s|:-]+\|\s*$", r)]
            for row in rows:
                for cell in row:
                    collect(cell)
            body.append(table(rows))
            continue
        numbered = re.match(r"^\s*\d+\.\s+(.*)$", line)
        bullet = re.match(r"^\s*[-*]\s+(.*)$", line)
        if numbered or bullet:
            flush()
            num_id = 1
            if numbered:
                lists.append(len(lists) + 2)
                num_id = lists[-1]
            pattern = r"^\s*\d+\.\s+(.*)$" if numbered else r"^\s*[-*]\s+(.*)$"
            while i < len(lines) and re.match(pattern, lines[i]):
                text = re.match(pattern, lines[i]).group(1)
                i += 1
                while i < len(lines) and lines[i].startswith("   ") and lines[i].strip():
                    text += " " + lines[i].strip()
                    i += 1
                collect(text)
                body.append(para(text, "ListParagraph", num=num_id, after=80))
            continue
        paragraph.append(line)
        i += 1
    flush()

    legend = [para("How to read this draft", "Heading1"),
              para("Highlighted text is not final. Yellow marks what is not decided or not "
                   "done yet; turquoise marks what is written but must be verified before "
                   "submission. Every open item is listed, in order, in the appendix "
                   "“Open items” at the end. Every number in the text and tables "
                   "was read from a file in results/ by tools/report/build_report.py; the "
                   "files are listed in the last appendix.")]
    rows = [["Marker", "Meaning", "In this draft"]]
    rows += [[f"**[{k}: …]**", meaning, str(counts[k])] for k, (_, meaning) in KINDS.items()]
    legend.append(table(rows, widths=[2200, 5160, 2000]))
    legend.append(para(""))
    if legend_at is not None and sum(counts.values()):  # a final draft has no legend
        body[legend_at:legend_at] = legend
    return "".join(body), lists, items, sources


def appendix(items: list[tuple[str, str, str]], sources: list[str]) -> str:
    out = ['<w:p><w:r><w:br w:type="page"/></w:r></w:p>']
    if items:  # a final draft has no open items, and no appendix for them
        out += [para("Appendix: open items", "Heading1"),
                para(f"{len(items)} open items, in the order they appear. Section is the "
                     "heading the item stands under.")]
        rows = [["#", "Section", "Kind", "What is open"]]
        rows += [[str(n), sec, f"**[{kind}]**", text] for n, (sec, kind, text) in
                 enumerate(items, start=1)]
        out.append(table(rows, widths=[500, 2300, 1300, 5260]))
    if sources:
        out.append(para("Appendix: files the numbers were read from", "Heading1"))
        out += [para(f"`{s}`", "ListParagraph", num=1, after=40) for s in sources]
    return "".join(out)


# ---- package parts

def styles_xml() -> str:
    def style(sid, name, ppr="", rpr="", kind="paragraph", based="Normal", extra=""):
        b = f'<w:basedOn w:val="{based}"/>' if based else ""
        return (f'<w:style w:type="{kind}" w:styleId="{sid}"><w:name w:val="{name}"/>{b}{extra}'
                f"<w:qFormat/><w:pPr>{ppr}</w:pPr><w:rPr>{rpr}</w:rPr></w:style>"
                if kind == "paragraph" else
                f'<w:style w:type="{kind}" w:styleId="{sid}"><w:name w:val="{name}"/>{b}'
                f"<w:rPr>{rpr}</w:rPr></w:style>")
    font = '<w:rFonts w:ascii="Calibri" w:hAnsi="Calibri" w:eastAsia="Calibri" w:cs="Calibri"/>'
    return (f'<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
            f'<w:styles xmlns:w="{W_NS}"><w:docDefaults><w:rPrDefault><w:rPr>{font}'
            '<w:sz w:val="22"/><w:szCs w:val="22"/><w:lang w:val="en-US"/></w:rPr></w:rPrDefault>'
            '<w:pPrDefault><w:pPr><w:spacing w:after="140" w:line="264" w:lineRule="auto"/>'
            "</w:pPr></w:pPrDefault></w:docDefaults>"
            '<w:style w:type="paragraph" w:default="1" w:styleId="Normal"><w:name w:val="Normal"/>'
            "<w:qFormat/></w:style>"
            + style("Title", "Title",
                    '<w:spacing w:before="0" w:after="200"/><w:jc w:val="center"/>',
                    f'{font}<w:b/><w:bCs/><w:color w:val="1F3864"/><w:sz w:val="36"/>'
                    '<w:szCs w:val="36"/>')
            + style("Heading1", "heading 1",
                    '<w:keepNext/><w:keepLines/><w:spacing w:before="360" w:after="120"/>'
                    '<w:outlineLvl w:val="0"/>',
                    f'{font}<w:b/><w:bCs/><w:color w:val="1F3864"/><w:sz w:val="28"/>'
                    '<w:szCs w:val="28"/>')
            + style("Heading2", "heading 2",
                    '<w:keepNext/><w:keepLines/><w:spacing w:before="240" w:after="80"/>'
                    '<w:outlineLvl w:val="1"/>',
                    f'{font}<w:b/><w:bCs/><w:color w:val="2F5496"/><w:sz w:val="24"/>'
                    '<w:szCs w:val="24"/>')
            + style("Caption", "caption", '<w:spacing w:before="60" w:after="200"/>',
                    '<w:i/><w:iCs/><w:color w:val="595959"/><w:sz w:val="18"/><w:szCs w:val="18"/>')
            + style("TableText", "Table Text", '<w:spacing w:before="20" w:after="20" w:line="240" '
                    'w:lineRule="auto"/>', "")
            + style("ListParagraph", "List Paragraph", '<w:ind w:left="360" w:hanging="360"/>', "")
            + style("CodeChar", "Code", rpr='<w:rFonts w:ascii="Consolas" w:hAnsi="Consolas" '
                    'w:cs="Consolas"/><w:color w:val="404040"/>', kind="character",
                    based="DefaultParagraphFont")
            + '<w:style w:type="character" w:default="1" w:styleId="DefaultParagraphFont">'
            '<w:name w:val="Default Paragraph Font"/><w:uiPriority w:val="1"/><w:semiHidden/>'
            "</w:style></w:styles>")


def numbering_xml(lists: list[int]) -> str:
    bullet = ('<w:abstractNum w:abstractNumId="0"><w:multiLevelType w:val="singleLevel"/>'
              '<w:lvl w:ilvl="0"><w:start w:val="1"/><w:numFmt w:val="bullet"/>'
              '<w:lvlText w:val="•"/><w:lvlJc w:val="left"/>'
              '<w:pPr><w:ind w:left="360" w:hanging="360"/></w:pPr></w:lvl></w:abstractNum>')
    decimal = ('<w:abstractNum w:abstractNumId="1"><w:multiLevelType w:val="singleLevel"/>'
               '<w:lvl w:ilvl="0"><w:start w:val="1"/><w:numFmt w:val="decimal"/>'
               '<w:lvlText w:val="%1."/><w:lvlJc w:val="left"/>'
               '<w:pPr><w:ind w:left="360" w:hanging="360"/></w:pPr></w:lvl></w:abstractNum>')
    nums = '<w:num w:numId="1"><w:abstractNumId w:val="0"/></w:num>'
    nums += "".join(f'<w:num w:numId="{n}"><w:abstractNumId w:val="1"/><w:lvlOverride '
                    f'w:ilvl="0"><w:startOverride w:val="1"/></w:lvlOverride></w:num>'
                    for n in lists)
    return (f'<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
            f'<w:numbering xmlns:w="{W_NS}">{bullet}{decimal}{nums}</w:numbering>')


def footer_xml() -> str:
    fld = ('<w:r><w:fldChar w:fldCharType="begin"/></w:r><w:r><w:instrText xml:space="preserve">'
           ' PAGE </w:instrText></w:r><w:r><w:fldChar w:fldCharType="separate"/></w:r>'
           '<w:r><w:t>1</w:t></w:r><w:r><w:fldChar w:fldCharType="end"/></w:r>')
    return (f'<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
            f'<w:ftr xmlns:w="{W_NS}"><w:p><w:pPr><w:jc w:val="center"/></w:pPr>'
            '<w:r><w:rPr><w:color w:val="808080"/><w:sz w:val="18"/></w:rPr>'
            '<w:t xml:space="preserve">LabLink report, draft · page </w:t></w:r>'
            f"{fld}</w:p></w:ftr>")


def write_docx(out: Path, body: str, lists: list[int], title: str) -> None:
    sect = ('<w:sectPr><w:footerReference w:type="default" r:id="rIdFooter"/>'
            '<w:pgSz w:w="12240" w:h="15840"/><w:pgMar w:top="1440" w:right="1440" '
            'w:bottom="1440" w:left="1440" w:header="720" w:footer="720" w:gutter="0"/></w:sectPr>')
    document = (f'<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
                f'<w:document xmlns:w="{W_NS}" xmlns:r="{R_NS}"><w:body>{body}<w:p/>{sect}'
                "</w:body></w:document>")
    now = datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")
    parts = {
        "[Content_Types].xml":
            '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
            '<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">'
            '<Default Extension="rels" ContentType="application/vnd.openxmlformats-package.'
            'relationships+xml"/><Default Extension="xml" ContentType="application/xml"/>'
            '<Override PartName="/word/document.xml" ContentType="application/vnd.'
            'openxmlformats-officedocument.wordprocessingml.document.main+xml"/>'
            '<Override PartName="/word/styles.xml" ContentType="application/vnd.'
            'openxmlformats-officedocument.wordprocessingml.styles+xml"/>'
            '<Override PartName="/word/numbering.xml" ContentType="application/vnd.'
            'openxmlformats-officedocument.wordprocessingml.numbering+xml"/>'
            '<Override PartName="/word/settings.xml" ContentType="application/vnd.'
            'openxmlformats-officedocument.wordprocessingml.settings+xml"/>'
            '<Override PartName="/word/footer1.xml" ContentType="application/vnd.'
            'openxmlformats-officedocument.wordprocessingml.footer+xml"/>'
            '<Override PartName="/docProps/core.xml" ContentType="application/vnd.'
            'openxmlformats-package.core-properties+xml"/>'
            '<Override PartName="/docProps/app.xml" ContentType="application/vnd.'
            'openxmlformats-officedocument.extended-properties+xml"/></Types>',
        "_rels/.rels":
            '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
            '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
            '<Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/'
            'relationships/officeDocument" Target="word/document.xml"/>'
            '<Relationship Id="rId2" Type="http://schemas.openxmlformats.org/package/2006/'
            'relationships/metadata/core-properties" Target="docProps/core.xml"/>'
            '<Relationship Id="rId3" Type="http://schemas.openxmlformats.org/officeDocument/2006/'
            'relationships/extended-properties" Target="docProps/app.xml"/></Relationships>',
        "word/_rels/document.xml.rels":
            '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
            '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
            '<Relationship Id="rIdStyles" Type="http://schemas.openxmlformats.org/officeDocument/'
            '2006/relationships/styles" Target="styles.xml"/>'
            '<Relationship Id="rIdNumbering" Type="http://schemas.openxmlformats.org/'
            'officeDocument/2006/relationships/numbering" Target="numbering.xml"/>'
            '<Relationship Id="rIdSettings" Type="http://schemas.openxmlformats.org/'
            'officeDocument/2006/relationships/settings" Target="settings.xml"/>'
            '<Relationship Id="rIdFooter" Type="http://schemas.openxmlformats.org/officeDocument/'
            '2006/relationships/footer" Target="footer1.xml"/></Relationships>',
        "word/document.xml": document,
        "word/styles.xml": styles_xml(),
        "word/numbering.xml": numbering_xml(lists),
        "word/footer1.xml": footer_xml(),
        "word/settings.xml":
            '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
            f'<w:settings xmlns:w="{W_NS}">'
            '<w:zoom w:percent="100"/><w:defaultTabStop w:val="720"/>'
            '<w:characterSpacingControl w:val="doNotCompress"/><w:compat><w:compatSetting '
            'w:name="compatibilityMode" w:uri="http://schemas.microsoft.com/office/word" '
            'w:val="15"/></w:compat></w:settings>',
        "docProps/core.xml":
            '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
            '<cp:coreProperties xmlns:cp="http://schemas.openxmlformats.org/package/2006/'
            'metadata/core-properties" xmlns:dc="http://purl.org/dc/elements/1.1/" '
            'xmlns:dcterms="http://purl.org/dc/terms/" xmlns:xsi="http://www.w3.org/2001/'
            f'XMLSchema-instance"><dc:title>{escape(title)}</dc:title>'
            "<dc:creator>Aram Ghulijanyan, Isabel Berdecio</dc:creator>"
            f'<dcterms:created xsi:type="dcterms:W3CDTF">{now}</dcterms:created>'
            f'<dcterms:modified xsi:type="dcterms:W3CDTF">{now}</dcterms:modified>'
            "</cp:coreProperties>",
        "docProps/app.xml":
            '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
            '<Properties xmlns="http://schemas.openxmlformats.org/officeDocument/2006/'
            'extended-properties"><Application>LabLink to_docx.py</Application></Properties>',
    }
    out.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as z:
        for name, xml in parts.items():
            z.writestr(name, xml)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--source", type=Path, default=Path("docs/report/build/report.md"))
    parser.add_argument("--out", type=Path, default=Path("docs/report/build/LabLink_report.docx"))
    args = parser.parse_args()
    md = args.source.read_text(encoding="utf-8")
    title = next((ln[2:].strip() for ln in md.splitlines() if ln.startswith("# ")), "LabLink")
    body, lists, items, sources = convert(md)
    write_docx(args.out, body + appendix(items, sources), lists, title)
    kinds = {}
    for _, kind, _ in items:
        kinds[kind] = kinds.get(kind, 0) + 1
    print(f"wrote {args.out}: {len(items)} open items "
          f"({', '.join(f'{k} {v}' for k, v in sorted(kinds.items()))}), {len(sources)} sources")


if __name__ == "__main__":
    main()
