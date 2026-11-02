"""LabLink final project proposal, one-page professional PDF, ASCII only."""
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import inch
from reportlab.lib import colors
from reportlab.platypus import (SimpleDocTemplate, Paragraph, Spacer, Table,
                                TableStyle, HRFlowable)

TEAL = colors.HexColor("#026873")
DARK = colors.HexColor("#1f2d33")
GRAY = colors.HexColor("#5a6b73")

title = ParagraphStyle("title", fontName="Helvetica-Bold", fontSize=18,
                       textColor=TEAL, leading=21, spaceAfter=2)
subtitle = ParagraphStyle("subtitle", fontName="Helvetica", fontSize=9.5,
                          textColor=GRAY, leading=12, spaceAfter=7)
h = ParagraphStyle("h", fontName="Helvetica-Bold", fontSize=10.5,
                   textColor=TEAL, leading=12, spaceBefore=5, spaceAfter=2)
body = ParagraphStyle("body", fontName="Helvetica", fontSize=9,
                      textColor=DARK, leading=11.0, spaceAfter=2)
bullet = ParagraphStyle("bullet", parent=body, leftIndent=14,
                        bulletIndent=4, spaceAfter=2)


def B(text):
    return Paragraph(text, bullet, bulletText="-")


doc = SimpleDocTemplate("LabLink_proposal.pdf", pagesize=letter,
                        leftMargin=0.8 * inch, rightMargin=0.8 * inch,
                        topMargin=0.55 * inch, bottomMargin=0.5 * inch,
                        title="LabLink Final Project Proposal",
                        author="Aram Ghulijanyan, Isabel Berdecio")

story = [
    Paragraph("LabLink", title),
    Paragraph("Final Project Proposal - PUBH 6854 Applied Computing in Health "
              "Data Science - October 7, 2026", subtitle),
    Paragraph("<b>Team members:</b> Aram Ghulijanyan, Isabel Berdecio", body),
    Paragraph("<b>Project title:</b> LabLink: retrieval-augmented mapping of "
              "free-text laboratory items to LOINC, with human-in-the-loop "
              "review", body),
    Paragraph("<b>Project type:</b> Software package / tool, with a small "
              "database component", body),
    Spacer(1, 2),
    HRFlowable(width="100%", thickness=0.6, color=colors.HexColor("#c9d8db"),
               spaceAfter=4),

    Paragraph("1. Problem statement", h),
    Paragraph("Hospital lab dictionaries are free text, and interoperability "
              "requires mapping them to a standard vocabulary like LOINC, "
              "which today is slow manual work. MIMIC-IV itself removed the "
              "LOINC codes from its lab items table because the mappings were "
              "unreliable, which makes it a realistic public testbed. Our "
              "question: how accurately can a retrieval-based pipeline with "
              "an LLM assign LOINC codes to free-text lab items, scored "
              "against the expert-curated MIMIC mapping, and which pipeline "
              "stages actually earn their place?", body),

    Paragraph("2. Data sources", h),
    B("<b>Input:</b> the d_labitems table (free-text lab labels, fluid, "
      "category) from the MIMIC-IV Clinical Database Demo v2.2 on PhysioNet. "
      "Openly downloadable, ODbL license, no credentialing required."),
    B("<b>Terminology:</b> the LOINC catalog from loinc.org. Free with "
      "registration; the license does not allow redistributing the table, so "
      "our repository documents the download and builds the catalog locally "
      "rather than committing it."),
    B("<b>Gold standard:</b> the community-curated d_labitems_to_loinc.csv "
      "mapping from the open MIT-LCP mimic-code repository, used for "
      "precision/recall scoring."),

    Paragraph("3. Planned methods and tools", h),
    Paragraph("A Python package, developed in git from day one with a conda "
              "environment file (Weeks 1, 2, 6, 7). The pipeline: regex-based "
              "normalization of lab labels (Week 4); embedding retrieval with "
              "sentence-transformers and FAISS over the locally built LOINC "
              "catalog; cross-encoder reranking; and an optional LLM stage "
              "that adjudicates only among the retrieved candidates, never "
              "free-generating codes. Low-confidence mappings go to a "
              "human-in-the-loop review step via a simple CLI. Catalog, "
              "predictions, and review decisions are stored in SQLite/DuckDB "
              "with a small query layer (Week 8), with pandas for data "
              "handling (Week 5). A Snakemake runner is a stretch goal once "
              "Week 10 covers workflow management.", body),

    Paragraph("4. Generative AI plan", h),
    Paragraph("AI appears in two places, on purpose. Inside the product, an "
              "LLM adjudicates ambiguous mappings; we validate it with an "
              "ablation study (retrieval only, plus reranker, plus LLM) "
              "scored as precision at 1 and at 5 against the curated gold "
              "standard, plus an error analysis of where each stage fails. "
              "The LLM is structurally prevented from hallucinating codes "
              "because it can only choose among retrieved candidates. In "
              "development, we will use Claude for code drafting and "
              "debugging, documented to the standard our labs already use: "
              "exact errors quoted, asking what an error means before asking "
              "for a fix, and stating how each fix was verified.", body),

    Paragraph("5. Team roles", h),
    B("<b>Aram Ghulijanyan:</b> architecture, the retrieval and LLM stages, "
      "integration."),
    B("<b>Isabel Berdecio:</b> evaluation harness, the ablation study, error "
      "analysis."),
    B("<b>Shared:</b> the database layer and review CLI split between us; "
      "report writing and the required Contributions section are joint. We "
      "are a two-person team."),

    Paragraph("6. Timeline", h),
]

rows = [["By", "Milestone"],
        ["Oct 17", "Repo scaffolded; LOINC downloaded and catalog built; "
                   "baseline retrieval returns candidates"],
        ["Oct 31", "Reranker and evaluation harness working; first precision "
                   "numbers (buffered around Lab 4, due Oct 28)"],
        ["Nov 11", "LLM stage and ablation done; working MVP for the in-class "
                   "check-in (buffered around Lab 5)"],
        ["Nov 25", "Human-in-the-loop review loop, database layer, error "
                   "analysis complete"],
        ["Dec 5", "Report draft and presentation slides"],
        ["Dec 7-9", "Presentation; final report by Dec 14"]]
cell = ParagraphStyle("cell", parent=body, fontSize=8.5, leading=10.3,
                      spaceAfter=0)
cellb = ParagraphStyle("cellb", parent=cell, fontName="Helvetica-Bold")
data = [[Paragraph(r[0], cellb if i == 0 else cell),
         Paragraph(r[1], cellb if i == 0 else cell)]
        for i, r in enumerate(rows)]
t = Table(data, colWidths=[0.8 * inch, 6.0 * inch])
t.setStyle(TableStyle([
    ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#c9d8db")),
    ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#eef4f5")),
    ("VALIGN", (0, 0), (-1, -1), "TOP"),
    ("LEFTPADDING", (0, 0), (-1, -1), 5),
    ("RIGHTPADDING", (0, 0), (-1, -1), 5),
    ("TOPPADDING", (0, 0), (-1, -1), 2),
    ("BOTTOMPADDING", (0, 0), (-1, -1), 2),
]))
story += [
    t,
    Paragraph("7. Risks and open questions", h),
    B("<b>Gold-standard coverage:</b> the curated mapping may not cover "
      "every demo lab item. Mitigation: verify coverage in week one; fall "
      "back to hand-labeling a 100-item subset, which doubles as the "
      "human-in-the-loop demonstration."),
    B("<b>Compute:</b> embedding roughly 59,000 LOINC concepts must run on "
      "laptops. Mitigation: it is a one-time CPU-viable job with a mid-size "
      "model, and we can swap a smaller model if needed."),
    B("<b>Scope:</b> the MVP is retrieval plus reranking plus evaluation; "
      "the LLM stage, review loop, and database layer are staged increments, "
      "each droppable without losing the required elements."),
]

doc.build(story)
src = open("build_proposal_pdf.py", encoding="utf-8").read()
assert all(ord(c) < 128 for c in src), "non-ASCII found in source"
print("saved LabLink_proposal.pdf (source is pure ASCII)")
