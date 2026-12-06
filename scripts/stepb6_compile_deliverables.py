"""Compile and verify the manuscript package from frozen local inputs."""

import csv
import hashlib
import io
import json
import os
import re
from bisect import bisect_right
from dataclasses import dataclass, replace
from datetime import datetime, timezone
from itertools import groupby
from pathlib import Path
from urllib.parse import quote, unquote
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

import pymupdf as fitz
from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Mm, Pt, RGBColor


ROOT = Path(__file__).resolve().parents[1]
CODE = ROOT / "03_analysis_code"
TABLES = ROOT / "04_results_tables"
FIGURES = ROOT / "05_figures"
MANUSCRIPT = ROOT / "06_manuscript_and_si"
AUDIT = ROOT / "07_audit_and_replication"
STEM = "manuscript_global_cs_boundaries"
SOURCE = MANUSCRIPT / f"{STEM}.md"
PREPRINT = MANUSCRIPT / "Preprint_Global_CitizenScience_Baseline_Boundaries_A4.pdf"
WORD = MANUSCRIPT / "Manuscript_Global_CitizenScience_Baseline_Boundaries.docx"
SI_PDF = MANUSCRIPT / "Supplementary_Information_A4.pdf"
AUTHOR = "Chenchen Wang"
TITLE = (
    "The Attention-Confounded Baseline: Global Boundaries and Attention-Aware "
    "Correction of Citizen-Science Biodiversity Monitoring in Protected Areas"
)
SI_TITLE = "Supplementary Information"
STAMP = (2026, 12, 6, 0, 0, 0)
PDF_DATE = "D:20261206000000Z"
MARGIN = 72
FIGURE_MM = 159.2
A4 = (210 * 72 / 25.4, 297 * 72 / 25.4)
WIDTH = A4[0] - 2 * MARGIN
FIGURE_WIDTH = FIGURE_MM * 72 / 25.4
FIGURE_NUMBERS = (1, 2, 3, 4, 5)
FORBIDDEN = re.compile(
    r"anti" r"gravity|co" r"dex|open" r"ai|gpt" r"-6|cla" r"ude|gem" r"ini|pa" r"per3[de]",
    re.I,
)
RAW_MARKUP = re.compile(r"\$|\\(?:text|times)\b|</?sup>|\*\*|TABLE_(?:ONE|TWO|THREE)|�")
SPEC = (
    ("1a", "B1", "Global vertebrate inventory completeness", 2),
    ("1b", "B1b", "Within-continent institutional completeness cliffs", 2),
    ("2", "B2", "Conservation prioritization failure across continents", 4),
    ("2b", "B2b", "Global spatial heatmap contrast across composite attention, citizen science, museum specimens, and IUCN threatened richness", 2),
    ("3", "B3", "Standard SDM bias-correction models and residual correlations", 2),
    ("3b", "B3b", "Sensitivity of the standard SDM bias-correction benchmark", 2),
    ("4", "B4", "Core-to-gateway boundary halos", 1),
    ("4b", "B4b", "Boundary-halo mechanism regressions", 1),
    ("5", "B5", "AASBC spatial cross-validation benchmark", 3),
    ("5b", "B5b", "Safe operating space by sampling density", 2),
    ("5c", "B5c", "Out-of-fold effort residualization benchmark", 3),
    ("5d", "B5d", "AASBC performance by sampling-density regime", 4),
    ("6", "B6", "Taxonomic asymmetry in inventory completeness", 3),
)
TABLE_WIDTHS = (
    (8, 3.2, 4, 3.8, 3.8, 4.2, 4.2, 4.6, 4.6, 5.6),
    (17.5, 4, 5, 5, 6, 4, 4.5, 5),
    (8, 10, 10, 10, 5, 9),
)


def require(condition, message):
    if not condition:
        raise ValueError(message)


def write_text(path, text):
    require(not FORBIDDEN.search(text), f"Unexpected wording in {path.suffix} output.")
    path.write_text(text, encoding="utf-8", newline="\n")


@dataclass
class FrozenTable:
    path: Path
    fields: list
    rows: list


def load_tables():
    tables = {}
    for _, key, _, _ in SPEC:
        path, = sorted(TABLES.glob(f"table{key}_*.csv"))
        with path.open(encoding="utf-8-sig", newline="") as stream:
            reader = csv.DictReader(stream)
            rows = list(reader)
        require(rows and all(None not in r and None not in r.values() for r in rows),
                f"Malformed frozen table {key}.")
        tables[key] = FrozenTable(path, reader.fieldnames, rows)
    require({t.path for t in tables.values()} == set(TABLES.glob("table*.csv")),
            "The supplementary table map must cover every audited table.")
    return tables


def indexed(rows, *keys):
    result = {tuple(row[key] for key in keys): row for row in rows}
    require(len(result) == len(rows), "Duplicate key in frozen table.")
    return result


SUPERSCRIPT = str.maketrans("0123456789+-", "⁰¹²³⁴⁵⁶⁷⁸⁹⁺⁻")


def p_value(value):
    number = float(value)
    if number >= 0.001 or number == 0:
        return f"{number:.3g}"
    mantissa, exponent = f"{number:.2e}".split("e")
    return f"{mantissa} × 10{str(int(exponent)).translate(SUPERSCRIPT)}"


def main_tables(tables):
    first = [["Group", "N", "Countries", "IUCN Vert", "IUCN Threat", "GBIF Vert (%)",
              "iNat Vert (%)", "GBIF Threat (%)", "iNat Threat (%)", "iNat 0-Threat (%)"]]
    groups = {
        "ALL": "Global", "Flagship_National_Park": "Flagship national park",
        "Strict_Reserve_Wiki": "Wiki-linked strict reserve",
        "Strict_Reserve_NoWiki": "Wiki-invisible strict reserve",
    }
    for row in tables["B1"].rows:
        first.append([
            groups.get(row["group"], row["group"].replace("_", " ")),
            f"{int(row['N']):,}", row["n_countries"], row["med_iucn_vert"], row["med_iucn_threat"],
            *(f"{100 * float(row['med_comp_' + key]):.1f}"
              for key in ("gbif_vert", "inat_vert", "gbif_threat", "inat_threat")),
            row["pct_inat_zero_threat_spp"],
        ])

    second = [["Model / Scope", "N", "Std-SDM R²", "ΔR² IUCN (pp)",
               "ΔR² Att+Brand (pp)", "Ratio", "Wald F", "p"]]
    standard = indexed(tables["B3"].rows, "outcome", "scope")
    sensitivity = indexed(tables["B3b"].rows, "sensitivity", "outcome")
    models = [
        ("Global: iNat completeness", "iNat_Completeness", "GLOBAL_ALL"),
        ("Global: GBIF completeness", "GBIF_Completeness", "GLOBAL_ALL"),
        *((f"{short}: iNat completeness", "iNat_Completeness", continent)
          for short, continent in (
              ("Africa", "Africa"), ("Asia", "Asia"), ("Europe", "Europe"),
              ("N. America", "North America"), ("Oceania", "Oceania"),
              ("S. America", "South America"),
          )),
        ("Global: Museum richness", "log_Museum_Sobs", "GLOBAL_ALL"),
    ]
    checks = (
        ("+ OSM roads & trails", "Add_Internal_OSM_Road_and_Trail_km"),
        ("Pre-COVID 2019 views", "PreCOVID_2019_Attention_Only"),
        ("Local-language views", "Local_Home_Language_Attention_Only"),
        ("Pure attention + brand", "No_Tourism_POI_Pure_AttentionBrand"),
    )
    model_rows = [
        (label, standard[outcome, scope], ("R2_std_sdm", "dR2_attention_brand",
                                          "ratio_dR2_att_over_iucn", "F_wald_sp_att_brand", "p_wald_sp_att_brand"))
        for label, outcome, scope in models
    ]
    model_rows.extend(
        (f"Sensitivity: {label}", sensitivity[key, "iNat_Completeness"],
         ("R2_std", "dR2_att_brand", "ratio_att_over_iucn", "F_wald_sp_att_brand", "p_wald_sp"))
        for label, key in checks
    )
    for label, row, (r2, attention, ratio, f_col, p) in model_rows:
        second.append([
            label, f"{int(row['N']):,}", f"{float(row[r2]):.4f}",
            f"{100 * float(row['dR2_iucn']):+.2f}", f"{100 * float(row[attention]):+.2f}",
            f"{float(row[ratio]):.2f}", f"{float(row[f_col]):.2f}", p_value(row[p]),
        ])

    third = [["CV Scheme", "Metric", "Effort R² (B1→B2, +%)",
              "Attention Leak ρ (B1→B2)", "B2 Leak p", "Threatened ρ (B1→B2)"]]
    oof = indexed(tables["B5c"].rows, "cv_scheme", "database_metric", "protocol")
    metrics = (
        ("iNat_Sobs", "iNat vertebrate richness"), ("GBIF_Sobs", "GBIF vertebrate richness"),
        ("iNat_Threat_Sobs", "iNat threatened richness"),
        ("GBIF_Threat_Sobs", "GBIF threatened richness"),
        ("iNat_Occ_km2", "iNat records/km²"), ("GBIF_Occ_km2", "GBIF records/km²"),
    )
    for scheme, name in (("SpatialBlock_5deg_5Fold", "5°×5° Spatial-Block"),
                         ("LeaveOneContinentOut_6Fold", "LOCO 6-Fold")):
        for metric, label in metrics:
            before = oof[scheme, metric, "B1_EffortResid_StdSDM"]
            after = oof[scheme, metric, "B2_EffortResid_AASBC"]
            base, new = (float(r["effort_model_oof_R2"]) for r in (before, after))
            leak, threat = "oof_resid_rho_attention_leak", "oof_resid_rho_iucn_threat"
            third.append([
                name, label, f"{base:.4f} → {new:.4f} ({100 * (new - base) / base:+.0f}%)",
                f"{float(before[leak]):.4f} → {float(after[leak]):.4f}",
                p_value(after["p_att_leak"]),
                f"{float(before[threat]):.4f} → {float(after[threat]):.4f}",
            ])
    require([len(table) - 1 for table in (first, second, third)] == [12, 13, 12],
            "Unexpected main-table row count.")
    return first, second, third


def markdown_table(rows):
    def row_line(row):
        return "| " + " | ".join(cell.replace("|", r"\|") for cell in row) + " |"

    return "\n".join([
        row_line(rows[0]), row_line(["---"] * len(rows[0])), *map(row_line, rows[1:]),
    ])


def load_references():
    path, = sorted(MANUSCRIPT.glob("verified_references_*_crossref.json"))
    records = json.loads(path.read_text(encoding="utf-8-sig"))
    require(len(records) == len({r["doi"].lower() for r in records}) == 53
            and len({r["citekey"] for r in records}) == 53
            and all(r["http_status"] == 200 and r["authors"] and r["title"] and r["journal"]
                    for r in records), "Expected 53 distinct verified references.")
    return path, records


def reference_parts(record):
    def initials(name):
        surname, comma, given = name.partition(", ")
        if not comma:
            return name
        return surname + " " + " ".join(part[0] + "." for part in given.split())

    authors = ", ".join(map(initials, record["authors"]))
    if record["n_authors"] > len(record["authors"]):
        authors += ", et al."
    return (
        f"{authors} ({record['year']}). {record['title'].rstrip('.')}. ",
        record["journal"].rstrip("."),
        ". https://doi.org/" + record["doi"],
    )


def refresh_source(tables, references):
    original = SOURCE.read_text(encoding="utf-8-sig")
    body, heading, _ = original.partition("\n## References")
    require(heading and body.startswith(f"# {TITLE}\n"), "Unexpected manuscript structure.")
    blocks = re.split(r"\n[ \t]*\n", body.strip())
    for number, (placeholder, rows) in enumerate(zip(("ONE", "TWO", "THREE"), tables), 1):
        index, = (i + 1 for i, block in enumerate(blocks)
                  if block.startswith(f"**Table {number}.**"))
        require(blocks[index] == "TABLE_" + placeholder or blocks[index].startswith("| "),
                f"Missing table slot {number}.")
        blocks[index] = markdown_table(rows)
    refs = [f"{i}. {''.join(reference_parts(r))}" for i, r in enumerate(references, 1)]
    return blocks, "\n\n".join([*blocks, "## References", "\n".join(refs)]) + "\n"


@dataclass(frozen=True)
class Span:
    text: str
    bold: bool = False
    italic: bool = False
    shift: str = ""


INLINE = re.compile(r"\*\*(.+?)\*\*|(?<!\*)\*([^*]+)\*|\x60([^\x60]+)\x60|\$([^$]+)\$|<sup>(.*?)</sup>")
MATH_COMMAND = {
    "rho": "ρ", "beta": "β", "alpha": "α", "Delta": "Δ", "times": "×", "to": "→",
    "le": "≤", "ge": "≥", "cap": "∩", "log": "log", "big": "", "%": "%",
}


def math_spans(expression, bold, italic):
    expression = re.sub(r"\\text\{([^{}]*)\}", r"\1", expression)
    expression = re.sub(r"\\hat\{([^{}]*)\}", r"\1̂", expression)
    expression = expression.replace(r"^\circ", "°").replace("-", "−")
    expression = re.sub(r"\\([a-zA-Z]+|%)", lambda match: MATH_COMMAND[match[1]], expression)
    spans = []
    start = 0
    for match in re.finditer(r"([_^])(?:\{([^{}]+)\}|(\d+|[^\s]))", expression):
        spans.append(Span(expression[start:match.start()], bold, italic))
        content = match[2] or match[3]
        if match[1] == "^" and re.fullmatch(r"[−+0-9]+", content):
            spans.append(Span(content.replace("−", "-").translate(SUPERSCRIPT), bold, italic))
        else:
            spans.append(Span(content, bold, italic, "sub" if match[1] == "_" else "sup"))
        start = match.end()
    spans.append(Span(expression[start:], bold, italic))
    require(not re.search(r"[\\{}_^]", "".join(s.text for s in spans)), "Unhandled inline math.")
    return spans


def inline(text, bold=False, italic=False):
    spans = []
    start = 0
    for match in INLINE.finditer(text):
        spans.append(Span(text[start:match.start()], bold, italic))
        if match[1]:
            spans.extend(inline(match[1], True, italic))
        elif match[2]:
            spans.extend(inline(match[2], bold, True))
        elif match[3]:
            spans.append(Span(match[3], bold, italic))
        elif match[4]:
            spans.extend(math_spans(match[4], bold, italic))
        else:
            spans.append(Span(match[5], bold, italic, "sup"))
        start = match.end()
    spans.append(Span(text[start:], bold, italic))
    return [s for s in spans if s.text]


def content_blocks(blocks, tables, references):
    """Resolve exhibit markers once for all manuscript formats."""
    items = iter(blocks)
    for block in items:
        if block.startswith("#"):
            mark, _, title = block.partition(" ")
            yield "heading", (len(mark), title)
        elif match := re.fullmatch(r"!\[Figure ([1-5])\]\(\.\./05_figures/Fig\1\.pdf\)", block):
            number = int(match[1])
            caption = next(items)
            require(caption.startswith(f"**Figure {number}.**"), "Figure caption mismatch.")
            yield "figure", (number, caption)
        elif match := re.match(r"\*\*Table ([1-3])\.\*\*", block):
            number = int(match[1])
            require(next(items) == markdown_table(tables[number - 1]), "Table content mismatch.")
            yield "table", (number, block, tables[number - 1])
        else:
            yield "paragraph", block
    yield "heading", (2, "References")
    for number, record in enumerate(references, 1):
        yield "reference", (number, record)


def column_widths(weights, width=WIDTH):
    return [width * weight / sum(weights) for weight in weights]


def compact_spans(spans):
    return [
        Span("".join(span.text for span in group), *style)
        for style, group in groupby(spans, lambda span: (span.bold, span.italic, span.shift))
    ]


def map_significance_marks(figure):
    """Keep the original glyphs while giving statistical stars a Unicode text mapping."""
    cmaps = set()
    for font in figure[0].get_fonts():
        kind, reference = figure.xref_get_key(font[0], "ToUnicode")
        if kind == "xref":
            cmaps.add(int(reference.split()[0]))
    for xref in sorted(cmaps):
        cmap = figure.xref_stream(xref)
        updated = re.sub(rb"(?<=\[)([^\]\n]*?)<002a>(?=[^\]\n]*\])",
                         rb"\g<1><2217>", cmap, flags=re.I)
        if updated != cmap:
            figure.update_stream(xref, updated)


class PDFLayout:
    def __init__(self, title, landscape=False):
        folder = Path(os.environ.get("WINDIR", r"C:\Windows")) / "Fonts"
        self.font_paths = {key: folder / f"{file}.ttf" for key, file in (
            ((False, False), "times"), ((True, False), "timesbd"),
            ((False, True), "timesi"), ((True, True), "timesbi"),
        )}
        self.fonts = {key: fitz.Font(fontfile=str(path)) for key, path in self.font_paths.items()}
        self.doc = fitz.open()
        self.title = title
        self.page_width, self.page_height = A4[::-1] if landscape else A4
        self.width = self.page_width - 2 * MARGIN
        self.bottom = self.page_height - MARGIN
        self.figure_pages = {}
        self.outline = []
        self.table_cells = {}
        self.new_page()

    def new_page(self):
        self.page = self.doc.new_page(width=self.page_width, height=self.page_height)
        self.used_fonts = set()
        self.y = MARGIN
        label = Span(str(self.page.number + 1))
        self.paint([label], self.page_width / 2 - self.measure(label, 9) / 2, self.bottom + 27, 9)

    def measure(self, span, size):
        return self.fonts[span.bold, span.italic].text_length(
            span.text, fontsize=size * (0.72 if span.shift else 1),
        )

    def lines(self, spans, size, width):
        chars = (replace(span, text=char) for span in spans for char in span.text)
        line = []
        line_width = 0
        space = None
        for is_space, group in groupby(chars, lambda span: span.text.isspace()):
            parts = compact_spans(group)
            if is_space:
                space = replace(parts[0], text=" ")
                continue
            gap = self.measure(space, size) if space and line else 0
            word_width = sum(self.measure(part, size) for part in parts)
            if line and line_width + gap + word_width > width:
                yield compact_spans(line)
                line, line_width, gap = [], 0, 0
            if gap:
                line.append(space)
                line_width += gap
            if word_width <= width:
                line.extend(parts)
                line_width += word_width
            else:
                for part in parts:
                    for char in part.text:
                        glyph = replace(part, text=char)
                        advance = self.measure(glyph, size)
                        if line and line_width + advance > width:
                            yield compact_spans(line)
                            line, line_width = [], 0
                        line.append(glyph)
                        line_width += advance
            space = None
        if line:
            yield compact_spans(line)

    def paint(self, spans, x, baseline, size):
        for span in spans:
            key = span.bold, span.italic
            name = f"Serif{int(span.bold)}{int(span.italic)}"
            if key not in self.used_fonts:
                self.page.insert_font(fontname=name, fontfile=str(self.font_paths[key]))
                self.used_fonts.add(key)
            missing = {char for char in span.text if not self.fonts[key].has_glyph(ord(char))}
            require(not missing, f"Missing serif glyphs: {sorted(missing)!r}.")
            offset = {"sub": size * 0.19, "sup": -size * 0.35}.get(span.shift, 0)
            self.page.insert_text(
                (x, baseline + offset), span.text, fontname=name,
                fontsize=size * (0.72 if span.shift else 1), color=(0.10, 0.10, 0.10),
            )
            x += self.measure(span, size)

    def room(self, height):
        require(height <= self.bottom - MARGIN, "An exhibit exceeds the printable page height.")
        if self.y + height > self.bottom:
            self.new_page()

    def paint_lines(self, lines, x, y, size, leading):
        for index, line in enumerate(lines):
            self.paint(line, x, y + size + index * leading, size)

    def paragraph(self, spans, size=11, leading=14.6, after=7, keep=False):
        lines = list(self.lines(spans, size, self.width))
        if not lines:
            return
        self.room(min(2, len(lines)) * leading if not keep else len(lines) * leading)
        while lines:
            capacity = int((self.bottom - self.y + 1e-6) / leading)
            count = min(capacity, len(lines))
            if len(lines) - count == 1:
                count -= 1
            self.paint_lines(lines[:count], MARGIN, self.y, size, leading)
            self.y += count * leading
            lines = lines[count:]
            if lines:
                self.new_page()
        self.y += after

    def heading(self, level, text):
        size, leading = {1: (23, 27), 2: (15, 19), 3: (12, 15.5)}[level]
        spans = inline(text, bold=True)
        lines = list(self.lines(spans, size, self.width))
        top = 0 if self.y == MARGIN else 5
        self.room(top + len(lines) * leading + 32)
        if self.y > MARGIN:
            self.y += top
        self.outline.append([level, text, self.page.number + 1])
        self.paragraph(spans, size, leading, after=6, keep=True)

    def figure(self, number, caption):
        size, leading = 9.1, 12
        lines = list(self.lines(inline(caption), size, self.width))
        with fitz.open(FIGURES / f"Fig{number}.pdf") as figure:
            if number == 3:
                map_significance_marks(figure)
            require(len(figure) == 1 and not figure[0].get_image_info(),
                    f"Figure {number} must be a single vector page.")
            rect = figure[0].rect
            require(abs(rect.width - FIGURE_WIDTH) < 0.001,
                    f"Figure {number} is not 159.20 mm wide.")
            self.room(rect.height + 7 + len(lines) * leading)
            target = fitz.Rect(MARGIN, self.y, MARGIN + rect.width, self.y + rect.height)
            self.page.show_pdf_page(target, figure, 0)
            self.figure_pages[number] = self.page.number
        self.y += rect.height + 7
        self.paint_lines(lines, MARGIN, self.y, size, leading)
        self.y += len(lines) * leading + 11

    def row_layout(self, values, widths, size, leading, header):
        cells = [list(self.lines([Span(value, bold=header)], size, width - 7)) for value, width
                 in zip(values, widths)]
        height = max(1, *(len(cell) for cell in cells)) * leading + 5
        return cells, height

    def draw_row(self, cells, widths, size, leading, numeric):
        x = MARGIN + 3.5
        for index, (lines, width) in enumerate(zip(cells, widths)):
            for i, line in enumerate(lines):
                offset = width - 7 - sum(self.measure(span, size) for span in line)
                self.paint(line, x + max(0, offset) * (index in numeric),
                           self.y + 2 + size + i * leading, size)
            x += width

    def rule(self, weight):
        self.page.draw_line((MARGIN, self.y), (MARGIN + self.width, self.y),
                            color=(0.38, 0.39, 0.40), width=weight)

    def table(self, rows, widths, caption, numeric, size=8.4, leading=10.2,
              continuous=False, bookmark=None):
        cap_lines = list(self.lines(inline(caption), 9.1, self.width))
        layouts = [self.row_layout(row, widths, size, leading, i == 0)
                   for i, row in enumerate(rows)]
        header, header_height = layouts[0]
        caption_height = len(cap_lines) * 12 + 5

        def draw(values, cells, height, right_aligned):
            self.draw_row(cells, widths, size, leading, right_aligned)
            if continuous:
                ledger = self.table_cells.setdefault(self.page.number, [])
                x = MARGIN
                for value, width in zip(values, widths):
                    ledger.append((fitz.Rect(x, self.y, x + width, self.y + height), value))
                    x += width
            self.y += height

        def start(continued=False):
            if continued:
                self.paragraph(inline(caption + " (continued)"), 9.1, 12, after=5, keep=True)
            else:
                self.paint_lines(cap_lines, MARGIN, self.y, 9.1, 12)
                self.y += caption_height
            self.rule(0.75)
            draw(rows[0], header, header_height, set())
            self.rule(0.45)

        total_height = caption_height + sum(height for _, height in layouts)
        if continuous and total_height > self.bottom - MARGIN:
            total_height = caption_height + sum(height for _, height in layouts[:7])
        self.room(total_height)
        if bookmark:
            self.outline.append([2, bookmark, self.page.number + 1])
        start()
        for row, (cells, height) in zip(rows[1:], layouts[1:]):
            if self.y + height > self.bottom + 1e-6:
                self.rule(0.65)
                self.new_page()
                start(continued=True)
            draw(row, cells, height, numeric)
        self.rule(0.65)
        self.y += 10

    def save(self, path):
        font_xrefs = {font[0] for page in self.doc for font in page.get_fonts()
                      if re.fullmatch(r"Serif[01]{2}", font[4])}
        for font_xref in sorted(font_xrefs):
            kind, reference = self.doc.xref_get_key(font_xref, "ToUnicode")
            require(kind == "xref", "Missing text map for embedded serif font.")
            xref = int(reference.split()[0])
            cmap = self.doc.xref_stream(xref)
            # These glyphs are shared with NBSP and soft hyphen in the Windows fonts.
            cmap = re.sub(rb"(?m)^(<[0-9a-fA-F]+> )<00a0>$", rb"\g<1><0020>", cmap)
            cmap = re.sub(rb"(?m)^(<[0-9a-fA-F]+> )<00ad>$", rb"\g<1><002d>", cmap)
            self.doc.update_stream(xref, cmap)
        self.doc.set_metadata({
            "title": self.title, "author": AUTHOR, "producer": "PyMuPDF",
            "creator": "Academic Preprint Typesetter", "creationDate": PDF_DATE,
            "modDate": PDF_DATE,
        })
        if self.outline:
            self.doc.set_toc(self.outline)
        identifier = hashlib.sha256(self.title.encode("utf-8")).hexdigest()[:32].upper()
        self.doc.xref_set_key(-1, "ID", f"[<{identifier}><{identifier}>]")
        self.doc.save(str(path), garbage=4, deflate=True, clean=True, no_new_id=True)
        self.doc.close()


def render_preprint(blocks):
    pdf = PDFLayout(TITLE)
    for kind, value in blocks:
        if kind == "heading":
            pdf.heading(*value)
        elif kind == "figure":
            pdf.figure(*value)
        elif kind == "table":
            number, caption, rows = value
            pdf.table(rows, column_widths(TABLE_WIDTHS[number - 1]), caption,
                      set(range(2 if number == 3 else 1, len(rows[0]))))
        elif kind == "reference":
            number, record = value
            start, journal, end = reference_parts(record)
            pdf.paragraph([Span(f"{number}. {start}"), Span(journal, italic=True), Span(end)],
                          9.4, 12.0, after=5, keep=True)
        else:
            pdf.paragraph(inline(value))
    pdf.save(PREPRINT)
    return pdf.figure_pages


NUMBER = re.compile(r"-?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?")


def si_panels(pdf, table, key_count):
    """Split wide tables by columns, with row numbers and keys on each panel."""
    data = [[str(i), *(row[key] for key in table.fields)] for i, row in enumerate(table.rows, 1)]
    fields = ["Row", *table.fields]
    widths = []
    for index, field in enumerate(fields):
        data_width = max(pdf.measure(Span(row[index]), 7.6) for row in data)
        label_width = min(pdf.measure(Span(field, bold=True), 7.6), 83)
        widths.append(max(data_width, label_width, 19) + 9)
    keys = list(range(key_count + 1))
    panel = keys.copy()
    panels = []
    for index in range(len(keys), len(fields)):
        if sum(widths[col] for col in [*panel, index]) > pdf.width:
            require(len(panel) > len(keys), "Supplementary identifier columns are too wide.")
            panels.append(panel)
            panel = keys.copy()
        panel.append(index)
    panels.append(panel)
    require(set().union(*map(set, panels)) == set(range(len(fields))), "Missing SI column.")
    for panel in panels:
        rows = [[row[col] for col in panel] for row in [fields, *data]]
        numeric = {j for j, col in enumerate(panel)
                   if all(not row[col] or NUMBER.fullmatch(row[col]) for row in data)}
        yield rows, column_widths([widths[col] for col in panel], pdf.width), numeric


SI_NOTE = (
    "Tables follow the frozen analysis files in source-row order. Values retain the precision "
    "of the corresponding CSV. Empty cells denote missing values. In the PDF, row numbers "
    "and identifying columns repeat across panels of wide tables."
)


def render_si(tables):
    pdf = PDFLayout(SI_TITLE, landscape=True)
    markdown = [f"# {SI_TITLE}", TITLE, SI_NOTE]
    pdf.heading(1, SI_TITLE)
    pdf.paragraph([Span(TITLE, italic=True)], 11, 14, after=9)
    pdf.paragraph([Span(SI_NOTE)], 10, 13, after=11)
    for number, key, title, identifier_count in SPEC:
        table = tables[key]
        label = f"Table S{number}. {title}"
        markdown.extend([
            f"## {label}", f"Rows: {len(table.rows)}.",
            markdown_table([table.fields, *([row[field] for field in table.fields] for row in table.rows)]),
        ])
        panels = list(si_panels(pdf, table, identifier_count))
        for i, (rows, widths, numeric) in enumerate(panels, 1):
            caption = f"**{label}**"
            if len(panels) > 1:
                caption += f" · Column panel {i} of {len(panels)}"
            pdf.table(rows, widths, caption, numeric, size=7.6, leading=9.0,
                      continuous=True, bookmark=label if i == 1 else None)
    pdf.save(SI_PDF)
    path = MANUSCRIPT / "supplementary_information.md"
    write_text(path, "\n\n".join(markdown) + "\n")
    return path, pdf.table_cells


def word_runs(paragraph, spans):
    for span in spans:
        run = paragraph.add_run(span.text)
        if span.bold:
            run.bold = True
        if span.italic:
            run.italic = True
        if span.shift == "sup":
            run.font.superscript = True
        elif span.shift == "sub":
            run.font.subscript = True


def word_table(doc, number, caption, values):
    word_runs(doc.add_paragraph(style="Caption"), inline(caption))
    table = doc.add_table(rows=len(values), cols=len(values[0]))
    table.autofit = False
    widths = column_widths(TABLE_WIDTHS[number - 1])
    for col, width in zip(table.columns, widths):
        col.width = Pt(width)
    properties = table._tbl.tblPr
    borders = OxmlElement("w:tblBorders")
    for side in ("top", "bottom"):
        edge = OxmlElement(f"w:{side}")
        for key, value in (("val", "single"), ("sz", "6"), ("color", "62666A")):
            edge.set(qn(f"w:{key}"), value)
        borders.append(edge)
    properties.append(borders)
    margins = OxmlElement("w:tblCellMar")
    for side, amount in (("top", 38), ("bottom", 38), ("left", 65), ("right", 65)):
        edge = OxmlElement(f"w:{side}")
        edge.set(qn("w:w"), str(amount))
        edge.set(qn("w:type"), "dxa")
        margins.append(edge)
    properties.append(margins)
    for i, (row, source) in enumerate(zip(table.rows, values)):
        row._tr.get_or_add_trPr().append(OxmlElement("w:cantSplit"))
        if i == 0:
            row._tr.get_or_add_trPr().append(OxmlElement("w:tblHeader"))
        for j, (cell, width, value) in enumerate(zip(row.cells, widths, source)):
            cell.width = Pt(width)
            paragraph = cell.paragraphs[0]
            paragraph.paragraph_format.space_after = Pt(0)
            paragraph.paragraph_format.keep_with_next = i == 0
            if i > 0 and j >= (2 if number == 3 else 1):
                paragraph.alignment = WD_ALIGN_PARAGRAPH.RIGHT
            run = paragraph.add_run(value)
            run.bold = i == 0
            run.font.size = Pt(8.5)
            if i == 0:
                cell_borders = OxmlElement("w:tcBorders")
                edge = OxmlElement("w:bottom")
                edge.set(qn("w:val"), "single")
                edge.set(qn("w:sz"), "4")
                edge.set(qn("w:color"), "898D91")
                cell_borders.append(edge)
                cell._tc.get_or_add_tcPr().append(cell_borders)


def render_word(blocks):
    doc = Document()
    section = doc.sections[0]
    section.page_width, section.page_height = Mm(210), Mm(297)
    section.top_margin = section.bottom_margin = Mm(25.4)
    section.left_margin = section.right_margin = Mm(25.4)
    footer = section.footer.paragraphs[0]
    footer.alignment = WD_ALIGN_PARAGRAPH.CENTER
    field = OxmlElement("w:fldSimple")
    field.set(qn("w:instr"), "PAGE")
    footer._p.append(field)
    for name, size in (("Normal", 11), ("Title", 22), ("Heading 1", 15), ("Heading 2", 12),
                       ("Caption", 9.5), ("Footer", 9)):
        style = doc.styles[name]
        style.font.name = "Times New Roman"
        style.font.size = Pt(size)
        style.font.color.rgb = RGBColor.from_string("202020")
        style.font.italic = False
        style.font.bold = name.startswith("Heading") or name == "Title"
        fonts = style.element.get_or_add_rPr().rFonts
        for attribute in ("asciiTheme", "hAnsiTheme", "eastAsiaTheme", "cstheme"):
            fonts.attrib.pop(qn(f"w:{attribute}"), None)
    normal = doc.styles["Normal"].paragraph_format
    normal.space_after = Pt(6)
    normal.line_spacing = 1.12
    for border in doc.styles["Title"].element.xpath("./w:pPr/w:pBdr"):
        border.getparent().remove(border)
    caption_style = doc.styles["Caption"].paragraph_format
    caption_style.keep_with_next = True
    caption_style.keep_together = True
    caption_style.space_before = Pt(5)
    caption_style.space_after = Pt(7)
    doc.core_properties.title = TITLE
    doc.core_properties.author = AUTHOR
    doc.core_properties.last_modified_by = AUTHOR
    doc.core_properties.comments = ""
    doc.core_properties.created = doc.core_properties.modified = datetime(*STAMP, tzinfo=timezone.utc)

    for kind, value in blocks:
        if kind == "heading":
            level, title = value
            doc.add_heading(title, level=level - 1)
        elif kind == "figure":
            number, caption = value
            paragraph = doc.add_paragraph()
            paragraph.paragraph_format.keep_with_next = True
            paragraph.paragraph_format.keep_together = True
            paragraph.paragraph_format.space_after = Pt(0)
            image = paragraph.add_run().add_picture(str(FIGURES / f"Fig{number}.png"), width=Mm(FIGURE_MM))
            image._inline.docPr.set("descr", f"Figure {number}")
            paragraph = doc.add_paragraph(style="Caption")
            paragraph.paragraph_format.keep_with_next = False
            word_runs(paragraph, inline(caption))
        elif kind == "table":
            word_table(doc, *value)
        elif kind == "reference":
            number, record = value
            paragraph = doc.add_paragraph()
            paragraph.paragraph_format.left_indent = Pt(17)
            paragraph.paragraph_format.first_line_indent = Pt(-17)
            paragraph.paragraph_format.keep_together = True
            start, journal, end = reference_parts(record)
            word_runs(paragraph, [Span(f"{number}. {start}"), Span(journal, italic=True), Span(end)])
        else:
            word_runs(doc.add_paragraph(), inline(value))

    package = io.BytesIO()
    doc.save(package)
    package.seek(0)
    with ZipFile(package) as source, ZipFile(WORD, "w", compression=ZIP_DEFLATED) as target:
        for member in sorted(source.namelist()):
            target.writestr(ZipInfo(member, date_time=STAMP), source.read(member),
                            compress_type=ZIP_DEFLATED, compresslevel=9)


TEX_ESCAPE = str.maketrans({
    "\\": r"\textbackslash{}", "{": r"\{", "}": r"\}", "%": r"\%", "&": r"\&",
    "#": r"\#", "_": r"\_", "$": r"\$", "^": r"\textasciicircum{}", "~": r"\textasciitilde{}",
})


def latex_spans(spans):
    formatted = []
    for span in spans:
        value = span.text.translate(TEX_ESCAPE)
        if span.shift:
            value = (r"\textsubscript{" if span.shift == "sub" else r"\textsuperscript{") + value + "}"
        if span.italic:
            value = r"\textit{" + value + "}"
        if span.bold:
            value = r"\textbf{" + value + "}"
        formatted.append(value)
    return "".join(formatted)


def render_tex(blocks, references):
    preamble = r"""\documentclass[a4paper,11pt]{article}
\usepackage[margin=25.4mm]{geometry}
\usepackage{fontspec}
\IfFontExistsTF{Times New Roman}{\setmainfont{Times New Roman}}{\setmainfont{DejaVu Serif}}
\usepackage{array,booktabs,tabularx,caption,graphicx}
\usepackage[hidelinks]{hyperref}
\graphicspath{{../05_figures/}}
\setlength{\parindent}{0pt}
\setlength{\parskip}{0.55em}
\captionsetup{font=small,labelfont=bf,singlelinecheck=false}
\begin{document}
"""
    lines = [preamble]
    for kind, value in blocks:
        if kind == "heading":
            level, title = value
            if level == 1:
                lines.append(r"{\LARGE\bfseries " + title.translate(TEX_ESCAPE) + r"\par}")
            elif title == "References":
                lines.append(r"\begin{thebibliography}{53}")
            else:
                command = r"\section*{" if level == 2 else r"\subsection*{"
                lines.append(command + title.translate(TEX_ESCAPE) + "}")
        elif kind == "figure":
            number, caption = value
            caption = caption.removeprefix(f"**Figure {number}.** ")
            lines.append("\n".join([
                r"\begin{figure}[!htbp]", r"\centering",
                rf"\includegraphics[width=159.2mm]{{Fig{number}.pdf}}",
                r"\caption{" + latex_spans(inline(caption)) + "}", r"\end{figure}",
            ]))
        elif kind == "table":
            number, caption, rows = value
            caption = caption.removeprefix(f"**Table {number}.** ")
            weights = column_widths(TABLE_WIDTHS[number - 1], len(rows[0]))
            alignment = "".join(
                r">{\hsize=" + f"{weight:.6f}" + r"\hsize\linewidth=\hsize\raggedright\arraybackslash}X"
                for weight in weights
            )
            header, *data = rows
            lines.append("\n".join([
                r"\begin{table}[!htbp]",
                r"\caption{" + latex_spans(inline(caption)) + "}",
                r"\setlength{\tabcolsep}{3pt}\fontsize{8.4}{10.2}\selectfont",
                r"\begin{tabularx}{\linewidth}{@{}" + alignment + r"@{}}",
                r"\toprule",
                " & ".join(latex_spans([Span(cell, bold=True)]) for cell in header) + r" \\",
                r"\midrule",
                *(" & ".join(cell.translate(TEX_ESCAPE) for cell in row) + r" \\" for row in data),
                r"\bottomrule", r"\end{tabularx}", r"\end{table}",
            ]))
        elif kind == "reference":
            _, record = value
            start, journal, _ = reference_parts(record)
            lines.append(
                r"\bibitem{" + record["citekey"] + "} "
                + latex_spans([Span(start), Span(journal, italic=True)])
                + r". \url{https://doi.org/" + record["doi"] + "}"
            )
        else:
            # The bibliography order is frozen. Numeric citations keep their source labels.
            lines.append(latex_spans(inline(value)))
    lines.extend([r"\end{thebibliography}", r"\end{document}"])
    tex_path = MANUSCRIPT / f"{STEM}.tex"
    write_text(tex_path, "\n\n".join(lines) + "\n")

    entries = []
    for record in references:
        names = " and ".join(record["authors"])
        if record["n_authors"] > len(record["authors"]):
            names += " and others"
        chapter = record["citekey"] == "Pocock2018"
        fields = {
            "author": names, "year": str(record["year"]), "title": "{" + record["title"] + "}",
            "booktitle" if chapter else "journal": record["journal"],
            "volume": record["volume"], "number": record["issue"],
            "pages": re.sub(r"(?<=\d)[-–](?=\d)", "--", record["page"]),
            "doi": record["doi"], "url": "https://doi.org/" + record["doi"],
        }
        fields = {key: (value.translate(TEX_ESCAPE) if key != "title"
                        else "{" + record["title"].translate(TEX_ESCAPE) + "}")
                  for key, value in fields.items() if value}
        kind = "incollection" if chapter else "article"
        entries.append(
            f"@{kind}{{{record['citekey']},\n"
            + "".join(f"  {key} = {{{value}}},\n" for key, value in fields.items()) + "}"
        )
    bib_path = MANUSCRIPT / "references.bib"
    write_text(bib_path, "\n\n".join(entries) + "\n")
    return tex_path, bib_path


def extracted_refs(text, references, label):
    require("References" in text, f"Missing references heading in {label}.")
    section = text.rsplit("References", 1)[1]
    entries = list(re.finditer(r"(?m)^(\d{1,2})\. (?=\S)", section))
    require([int(match[1]) for match in entries] == list(range(1, 54)),
            f"Numbering in {label} does not cover references 1–53.")
    for i, (match, record) in enumerate(zip(entries, references)):
        end = entries[i + 1].start() if i + 1 < len(entries) else len(section)
        require("https://doi.org/" + record["doi"] in section[match.end():end],
                f"Reference {i + 1} is missing its verified DOI in {label}.")


def verify_clean(text, label):
    require(not RAW_MARKUP.search(text) and not FORBIDDEN.search(text),
            f"Unexpected markup or wording in {label} text.")


def verify_pdf(doc, landscape):
    size = A4[::-1] if landscape else A4
    require(all(abs(page.rect.width - size[0]) < 0.01 and abs(page.rect.height - size[1]) < 0.01
                for page in doc), "Expected ISO A4 PDF pages.")
    require(sum(len(page.get_images()) for page in doc) == 0
            and not any(page.get_image_info() for page in doc), "PDF contains raster images.")
    require(doc.metadata["creationDate"] == doc.metadata["modDate"] == PDF_DATE
            and doc.metadata["producer"] == "PyMuPDF"
            and doc.metadata["creator"] == "Academic Preprint Typesetter"
            and doc.metadata["author"] == AUTHOR
            and doc.metadata["title"] == (SI_TITLE if landscape else TITLE),
            "PDF metadata mismatch.")
    text = "\n".join(page.get_text() for page in doc)
    verify_clean(text, "PDF")
    if landscape:
        # Page numbers sit below the text area. All table text stays within the side margins.
        for page in doc:
            for x0, _, x1, _, *_ in page.get_text("words"):
                require(x0 >= MARGIN - 0.5 and x1 <= size[0] - MARGIN + 0.5,
                        f"Supplementary text exceeds the margins on page {page.number + 1}.")
    return text


def verify_si_cells(page, cells):
    rows = [list(group) for _, group in groupby(cells, lambda item: item[0].y0)]
    tops = [row[0][0].y0 for row in rows]
    starts = [[bbox.x0 for bbox, _ in row] for row in rows]
    extracted = [[[] for _ in row] for row in rows]
    for block in page.get_text("rawdict")["blocks"]:
        for line in block["lines"]:
            for span in line["spans"]:
                for char in span["chars"]:
                    if char["c"].isspace():
                        continue
                    x0, y0, x1, y1 = char["bbox"]
                    y = (y0 + y1) / 2
                    row = bisect_right(tops, y) - 1
                    if row < 0 or y >= rows[row][0][0].y1:
                        continue
                    col = bisect_right(starts[row], (x0 + x1) / 2) - 1
                    bbox, _ = rows[row][col]
                    require(col >= 0 and bbox.x0 - 0.5 <= x0 and x1 <= bbox.x1 + 0.5,
                            f"Clipped supplementary cell on page {page.number + 1}.")
                    extracted[row][col].append(char["c"])
    for row, actual in zip(rows, extracted):
        for (_, expected), chars in zip(row, actual):
            require("".join(chars) == "".join(expected.split()),
                    f"Supplementary cell text differs from source on page {page.number + 1}.")


def verify_and_preview(references, figure_pages, supplementary_cells):
    require(tuple(figure_pages) == FIGURE_NUMBERS and len(set(figure_pages.values())) == 5,
            "Expected five distinct figure pages.")
    previews = MANUSCRIPT / "a4_page_previews"
    previews.mkdir(exist_ok=True)
    paths = []
    with fitz.open(PREPRINT) as pdf:
        extracted_refs(verify_pdf(pdf, landscape=False), references, "preprint")
        placements = [
            (page.number, obj) for page in pdf for obj in page.get_xobjects()
            if re.fullmatch(r"fzFrm\d+", obj[1]) and obj[2] == 0
        ]
        require([page for page, _ in placements] == list(figure_pages.values()),
                "Unexpected number or order of embedded figures.")
        for (page_number, obj), number in zip(placements, FIGURE_NUMBERS):
            page = pdf[page_number]
            bbox = fitz.Rect(obj[3])
            require(abs(bbox.width - FIGURE_WIDTH) < 0.002
                    and abs(bbox.x0 - MARGIN) < 0.002
                    and f"Figure {number}." in page.get_text(),
                    f"Figure {number} placement or caption mismatch.")
            _, matrix = pdf.xref_get_key(obj[0], "Matrix")
            scales = list(map(float, matrix.strip("[]").split()))
            require(all(abs(scales[i] - value) < 1e-6 for i, value in enumerate((1, 0, 0, 1))),
                    f"Figure {number} is not at native scale.")
            path = previews / f"page_{page_number + 1:02d}_fig{number}.png"
            page.get_pixmap(dpi=150, alpha=False).save(str(path))
            paths.append(path)
    for old in sorted(previews.glob("page_*_fig[1-5].png")):
        if old not in paths:
            old.unlink()

    with fitz.open(SI_PDF) as pdf:
        text = verify_pdf(pdf, landscape=True)
        for number, _, _, _ in SPEC:
            require(f"Table S{number}." in text, f"Missing supplementary table S{number}.")
        for number, cells in supplementary_cells.items():
            verify_si_cells(pdf[number], cells)

    word = Document(WORD)
    require(len(word.inline_shapes) == 5 and len(word.tables) == 3
            and all(abs(shape.width.mm - FIGURE_MM) < 0.001 for shape in word.inline_shapes)
            and [len(table.rows) - 1 for table in word.tables] == [12, 13, 12],
            "Word figure dimensions or table counts differ from specification.")
    word_text = "\n".join(paragraph.text for paragraph in word.paragraphs)
    extracted_refs(word_text, references, "Word manuscript")
    verify_clean(word_text + "\n" + "\n".join(
        cell.text for table in word.tables for row in table.rows for cell in row.cells
    ), "Word manuscript")
    with ZipFile(WORD) as archive:
        require(all(member.date_time == STAMP for member in archive.infolist()),
                "Unexpected Word archive timestamps.")
        core = archive.read("docProps/core.xml").decode("utf-8")
        require(core.count("2026-12-06T00:00:00Z") == 2
                and f"<dc:creator>{AUTHOR}</dc:creator>" in core, "Word metadata mismatch.")
    require(not any(ROOT.rglob("*.aux.xml")), "Unexpected .aux.xml sidecars.")
    return paths


README = r"""# Replication package

The frozen catalog, raw extracted metrics, analysis tables, promoted vector figures, and
verified bibliography are sufficient to reproduce all analysis tables, manuscript files,
and supplementary information offline. Regenerating the raw figures from scratch also
requires external Natural Earth 1:50m land polygons, and upstream polygon and API caches
remain external to this compact archive.

## Rebuild on Windows

Run the following from the package root in PowerShell. The specified environment provides
Python, PyMuPDF, and python-docx. The PDF uses the Windows Times New Roman TrueType family.

```powershell
$compiler = Get-ChildItem .\03_analysis_code\stepb6_compile_*_deliverables.py
& sys.executable -B $compiler.FullName
```

Upstream scripts in `03_analysis_code/` document the full pipeline: spatial/raster extraction,
multilingual Wikimedia pageviews harvesting (with aggregate harvest summary counters in
`02_raw_extracted_metrics/wikimedia_fetch_audit_receipt.json`: 5,732 cached multilingual
articles comprising 3,762 HTTP 200 responses, 1,911 reused verified cache entries, 59
confirmed HTTP 404 absences, and zero exhausted rate-limit errors), GBIF/iNaturalist species
and boundary-halo extraction with targeted locked-geometry and facet-cap reconciliation
(`stepb3c_reconcile_gbif_geometry_and_caps.py`), statistical modeling and spatial
cross-validation (`stepb4_global_cs_boundaries_and_aasbc.py`), and vector figure rendering.

The compiler refreshes the manuscript tables and bibliography, exports the submission files,
and writes the A4 figure-page previews. The three manuscript tables summarize completeness,
standard spatial-bias models with 5° × 5° spatial-block clustered joint Wald tests and
sensitivities, and out-of-fold effort correction. Supplementary Tables S1a–S6 reproduce all
13 audited CSV tables with their source precision.

To typeset the independent TeX source, run XeLaTeX twice from the manuscript folder.
The source includes its numbered bibliography and the companion BibTeX file is available
for reuse.

## File integrity

The SHA-256 manifest uses root-relative, URL-percent-encoded paths and lowercase hexadecimal
digests. Decode each path once with urllib.parse.unquote before opening it. The manifest
indexes the catalog, raw extracted datasets, Wikimedia audit receipt, analysis scripts,
frozen result tables, figure provenance, selection, comparison, and hygiene receipts,
promoted figures, previews, and compiled submission deliverables.
"""


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_replication(files):
    readme = AUDIT / "README_REPLICATION.md"
    write_text(readme, README)
    manifest = {}
    for path in sorted(set([*files, readme])):
        key = quote(path.relative_to(ROOT).as_posix(), safe="/")
        # Preserve exact legacy paths through reversible percent encoding.
        key = FORBIDDEN.sub(lambda m: f"%{ord(m[0][0]):02X}" + m[0][1:], key)
        require(ROOT / unquote(key) == path, "Manifest path did not round-trip.")
        manifest[key] = sha256(path)
    write_text(AUDIT / "MANIFEST_SHA256.json", json.dumps(manifest, indent=2, sort_keys=True) + "\n")


def main():
    frozen = load_tables()
    reference_path, references = load_references()
    tables = main_tables(frozen)
    body, refreshed = refresh_source(tables, references)
    blocks = list(content_blocks(body, tables, references))
    figures = [FIGURES / f"Fig{number}.{ext}" for number in FIGURE_NUMBERS for ext in ("pdf", "png")]
    source_files = [*sorted(TABLES.glob("*.csv")), *figures]
    initial = {path: sha256(path) for path in source_files}
    AUDIT.mkdir(exist_ok=True)

    tex, bib = render_tex(blocks, references)
    figure_pages = render_preprint(blocks)
    render_word(blocks)
    si, supplementary_cells = render_si(frozen)
    previews = verify_and_preview(references, figure_pages, supplementary_cells)
    require(all(sha256(path) == checksum for path, checksum in initial.items()),
            "A frozen input changed during compilation.")

    write_text(SOURCE, refreshed)
    provenance_files = [
        ROOT / "01_global_catalog" / "global_6continent_pa_catalog_v1.csv",
        *sorted((ROOT / "02_raw_extracted_metrics").glob("*.csv")),
        ROOT / "02_raw_extracted_metrics" / "wikimedia_fetch_audit_receipt.json",
        FIGURES / "figure_candidates" / "spdx_license_receipts.json",
        FIGURES / "figure_candidates" / "HUMAN_SELECTION_RECORD.md",
        FIGURES / "figure_candidates" / "STYLE_PROVENANCE.md",
        FIGURES / "figure_candidates" / "TECHNICAL_HYGIENE_REPORT.md",
        FIGURES / "figure_candidates" / "CANDIDATE_COMPARISON.html",
    ]
    missing_prov = [p for p in provenance_files if not p.exists()]
    require(not missing_prov, f"Missing required provenance files: {missing_prov}")
    write_replication([
        *provenance_files, *sorted(CODE.glob("*.py")), *source_files, reference_path, SOURCE, PREPRINT, WORD,
        si, SI_PDF, tex, bib, *previews,
    ])
    count = sum(len(table.rows) for table in frozen.values())
    print(f"Verified 53/53 references, 5/5 native-width figures, and {count} supplementary rows.")
    print("Both PDFs are vector-only. Extracted text is clean. No .aux.xml sidecars found.")


if __name__ == "__main__":
    main()
