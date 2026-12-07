"""
parser.py — Format-specific document parsers.

Each parser returns list[DocumentElement] instead of a flat string.
This preserves headings, lists, and tables so the chunker can produce
self-contained, contextually rich retrieval chunks.

Supported formats:
  .pdf  — pdfplumber: text + basic table extraction, page-number tracking
  .docx — python-docx: paragraphs and tables in true document order,
          paragraph styles used to detect heading levels
  .txt  — heuristic detection of headings, lists, tables, key-value pairs
"""

from __future__ import annotations

import re
from pathlib import Path

import pdfplumber
from docx import Document
from docx.oxml.ns import qn
from docx.table import Table as DocxTable
from docx.text.paragraph import Paragraph as DocxParagraph

from app.services.document_model import DocumentElement, make_element

# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


def parse_document(file_path: Path) -> list[DocumentElement]:
    """Parse a file and return an ordered list of DocumentElement objects.

    Args:
        file_path: Path to a .pdf, .docx, or .txt file.

    Returns:
        Ordered list of DocumentElement objects.

    Raises:
        ValueError: Unsupported file extension.
    """
    suffix = file_path.suffix.lower()
    if suffix == ".pdf":
        return _parse_pdf(file_path)
    elif suffix == ".docx":
        return _parse_docx(file_path)
    elif suffix == ".txt":
        return _parse_txt(file_path)
    raise ValueError(
        f"Unsupported file type: {suffix!r}. Allowed: .pdf, .docx, .txt"
    )


def parse_txt_string(text: str) -> list[DocumentElement]:
    """Parse a plain text string directly, without reading from disk.

    Used by the backward-compatible chunk_text() wrapper in chunker.py
    and by the evaluation pipeline when working with pre-extracted text.
    """
    return _parse_txt_lines(text.splitlines(), page_number=None)


def elements_to_plain_text(elements: list[DocumentElement]) -> str:
    """Flatten elements back to a plain text string.

    Used for content-hash deduplication and for saving the .txt snapshot
    in data/processed/ (which the eval pipeline reads back as raw text).
    """
    return "\n\n".join(el.text for el in elements if el.text.strip())


# ---------------------------------------------------------------------------
# PDF parser
# ---------------------------------------------------------------------------


def _parse_pdf(path: Path) -> list[DocumentElement]:
    """Extract structured elements from a PDF using pdfplumber.

    Per-page strategy:
      1. Extract the full page text and classify each line with TXT heuristics.
      2. Extract tables via pdfplumber's layout engine and append them after
         the text elements for that page.

    Limitation: pdfplumber cannot reliably correlate table positions with
    surrounding text line numbers, so tables are placed at page-end rather
    than interleaved at the exact source location.  For most document types
    (resumes, policies, reports) this produces acceptable ordering.
    """
    elements: list[DocumentElement] = []

    with pdfplumber.open(path) as pdf:
        for page_num, page in enumerate(pdf.pages, start=1):
            raw_text = page.extract_text() or ""
            if raw_text.strip():
                line_elements = _parse_txt_lines(
                    raw_text.splitlines(), page_number=page_num
                )
                elements.extend(line_elements)

            # Tables — extracted separately and appended after text.
            for raw_table in page.extract_tables() or []:
                el = _raw_table_to_element(raw_table, page_num)
                if el is not None:
                    elements.append(el)

    return elements


def _raw_table_to_element(
    table: list[list[str | None]], page_number: int
) -> DocumentElement | None:
    """Convert pdfplumber table data to a DocumentElement, or None if empty."""
    if not table:
        return None
    rows = [
        [
            str(cell).replace("\n", " ").strip() if cell is not None else ""
            for cell in row
        ]
        for row in table
    ]
    if all(cell == "" for row in rows for cell in row):
        return None
    md = _table_rows_to_markdown(rows)
    return make_element("table", md, page_number=page_number) if md else None


# ---------------------------------------------------------------------------
# DOCX parser
# ---------------------------------------------------------------------------

# Word paragraph style names (lower-case) → heading level.
_DOCX_HEADING_STYLES: dict[str, int] = {
    "title": 1,
    "subtitle": 2,
    "heading 1": 1,
    "heading 2": 2,
    "heading 3": 3,
    "heading 4": 4,
    "heading 5": 5,
    "heading 6": 6,
    # Word levels 7-9 have no Markdown equivalent; clamp to 6.
    "heading 7": 6,
    "heading 8": 6,
    "heading 9": 6,
}

_DOCX_LIST_STYLES: frozenset[str] = frozenset(
    {
        "list",
        "list paragraph",
        "list bullet",
        "list bullet 2",
        "list bullet 3",
        "list bullet 4",
        "list bullet 5",
        "list number",
        "list number 2",
        "list number 3",
        "list number 4",
        "list number 5",
        "list continue",
        "list continue 2",
        "list continue 3",
    }
)


def _parse_docx(path: Path) -> list[DocumentElement]:
    """Parse a DOCX in document order: paragraphs and tables interleaved.

    Iterates the raw XML body so tables appear between the paragraphs that
    surround them, not all appended at the end.  Uses paragraph style names
    to detect heading levels.
    """
    doc = Document(str(path))
    elements: list[DocumentElement] = []
    _collect_docx_children(doc.element.body, doc, elements)
    return elements


def _collect_docx_children(parent, doc: Document, elements: list[DocumentElement]) -> None:
    """Recursively collect elements from a DOCX XML node, handling sdt wrappers."""
    for child in parent:
        tag = child.tag.split("}")[-1] if "}" in child.tag else child.tag

        if tag == "p":
            para = DocxParagraph(child, doc)
            text = para.text.strip()
            if text:
                elements.append(_classify_docx_paragraph(para, text))

        elif tag == "tbl":
            table = DocxTable(child, doc)
            md = _docx_table_to_markdown(table)
            if md:
                elements.append(make_element("table", md))

        elif tag == "sdt":
            # Unwrap content control — recurse into sdtContent if present.
            sdt_content = child.find(qn("w:sdtContent"))
            if sdt_content is not None:
                _collect_docx_children(sdt_content, doc, elements)


def _classify_docx_paragraph(para: DocxParagraph, text: str) -> DocumentElement:
    """Map a DOCX paragraph to a DocumentElement based on its style."""
    style_name = (para.style.name or "").lower()
    heading_level = _DOCX_HEADING_STYLES.get(style_name)

    if heading_level is not None:
        return make_element(
            "heading",
            text,
            heading_level=heading_level,
            style=style_name,
        )

    if style_name in _DOCX_LIST_STYLES or _is_list_item(text):
        return make_element("list_item", text, style=style_name)

    return make_element("paragraph", text, style=style_name)


def _docx_table_to_markdown(table: DocxTable) -> str:
    """Convert a python-docx Table to a Markdown table string."""
    rows: list[list[str]] = []
    for row in table.rows:
        cells = [cell.text.replace("\n", " ").strip() for cell in row.cells]
        rows.append(cells)
    return _table_rows_to_markdown(rows) if rows else ""


# ---------------------------------------------------------------------------
# TXT parser
# ---------------------------------------------------------------------------


def _parse_txt(path: Path) -> list[DocumentElement]:
    raw = path.read_text(encoding="utf-8", errors="replace")
    return _parse_txt_lines(raw.splitlines(), page_number=None)


def _parse_txt_lines(
    lines: list[str],
    page_number: int | None,
) -> list[DocumentElement]:
    """Classify plain-text lines into DocumentElements using heuristics.

    Lines are first grouped into blocks by blank-line separation.  Blocks
    where every non-empty line is a pipe row are emitted as tables before
    individual line classification runs.

    Detection priority within a block (first match wins):
      1. Multi-line pipe table (entire block)
      2. Markdown heading (#, ##, …)
      3. Numbered heading  (1. Title, 1.1 Title)
      4. List item         (-, *, •, –, N., N))
      5. Single pipe row   (isolated table row)
      6. Key-value line    (Key: Value or Key = Value)
      7. URL-only line
      8. Uppercase heading (ALL CAPS, short, no trailing punctuation)
      9. Paragraph         (default)
    """
    elements: list[DocumentElement] = []
    blocks = _group_into_blocks(lines)

    for block in blocks:
        non_empty = [ln for ln in block if ln.strip()]
        if not non_empty:
            continue

        # Detect multi-line pipe table block.
        if len(non_empty) >= 2 and all(_is_pipe_row(ln) for ln in non_empty):
            rows = [_split_pipe_row(ln) for ln in non_empty]
            # Drop markdown separator rows (|---|---|).
            rows = [
                r
                for r in rows
                if not all(
                    re.match(r"^[-:]+$", c.strip()) for c in r if c.strip()
                )
            ]
            md = _table_rows_to_markdown(rows)
            if md:
                elements.append(make_element("table", md, page_number=page_number))
            continue

        # Classify each line individually.
        for line in block:
            stripped = line.strip()
            if not stripped:
                continue
            el = _classify_txt_line(stripped, page_number)
            if el is not None:
                elements.append(el)

    return elements


def _classify_txt_line(stripped: str, page_number: int | None) -> DocumentElement | None:
    """Return a DocumentElement for a single non-empty line, or None."""

    # Markdown heading: # Heading, ## Subheading, etc.
    m = re.match(r"^(#{1,6})\s+(.+)$", stripped)
    if m:
        return make_element(
            "heading",
            m.group(2).strip(),
            page_number=page_number,
            heading_level=len(m.group(1)),
        )

    # Numbered heading: multi-level only — "1.1 Title", "2.3 Overview", "1.1.2 Details"
    # Bare "1. text" is left for list-item detection below because it is
    # ambiguous with numbered list items in the single-level case.
    m = re.match(r"^(\d+\.\d+(?:\.\d+)*)\.?\s+([A-Z].{2,80})$", stripped)
    if m and _is_heading_candidate(m.group(2)):
        level = min(stripped.count(".") + 1, 6)
        return make_element(
            "heading",
            stripped,
            page_number=page_number,
            heading_level=level,
        )

    # List item: -, *, •, –, or "N." / "N)"
    if _is_list_item(stripped):
        return make_element("list_item", stripped, page_number=page_number)

    # Single pipe row (isolated, not part of a multi-line block above).
    if _is_pipe_row(stripped):
        cells = _split_pipe_row(stripped)
        md = _table_rows_to_markdown([cells])
        return make_element("table", md, page_number=page_number) if md else None

    # URL-only line — must be checked before key-value because URLs contain ":".
    if re.match(r"^https?://\S+$", stripped):
        return make_element("link", stripped, page_number=page_number)

    # Key-value: "Key: value" or "Key = value", short key (≤4 words).
    m = re.match(r"^([A-Za-z][A-Za-z0-9 ]{1,30})\s*[:=]\s*(.{1,})$", stripped)
    if m and len(m.group(1).split()) <= 4:
        return make_element("key_value", stripped, page_number=page_number)

    # Uppercase heading: ALL CAPS, 2+ words, ≤80 chars, no trailing punctuation.
    if _is_uppercase_heading(stripped):
        return make_element(
            "heading",
            stripped,
            page_number=page_number,
            heading_level=2,
        )

    # Default: paragraph.
    return make_element("paragraph", stripped, page_number=page_number)


# ---------------------------------------------------------------------------
# Shared table helpers
# ---------------------------------------------------------------------------


def _table_rows_to_markdown(rows: list[list[str]]) -> str:
    """Convert a list of string rows to a Markdown table."""
    if not rows:
        return ""
    max_cols = max(len(r) for r in rows)
    if max_cols == 0:
        return ""
    padded = [r + [""] * (max_cols - len(r)) for r in rows]
    header = "| " + " | ".join(padded[0]) + " |"
    sep = "| " + " | ".join("---" for _ in padded[0]) + " |"
    body = ["| " + " | ".join(r) + " |" for r in padded[1:]]
    return "\n".join([header, sep] + body)


def _is_pipe_row(line: str) -> bool:
    return line.count("|") >= 2


def _split_pipe_row(line: str) -> list[str]:
    parts = line.split("|")
    if parts and not parts[0].strip():
        parts = parts[1:]
    if parts and not parts[-1].strip():
        parts = parts[:-1]
    return [c.strip() for c in parts]


# ---------------------------------------------------------------------------
# Text classification helpers
# ---------------------------------------------------------------------------


def _group_into_blocks(lines: list[str]) -> list[list[str]]:
    """Group lines into paragraphs separated by blank lines."""
    blocks: list[list[str]] = []
    current: list[str] = []
    for line in lines:
        if line.strip() == "":
            if current:
                blocks.append(current)
                current = []
        else:
            current.append(line)
    if current:
        blocks.append(current)
    return blocks


def _is_list_item(text: str) -> bool:
    return bool(
        re.match(r"^[-*•◦▪–]\s+\S", text)
        or re.match(r"^\d+[.)]\s+\S", text)
    )


def _is_heading_candidate(text: str) -> bool:
    """True for short text without sentence-ending punctuation."""
    return (
        len(text) <= 100
        and not text.rstrip().endswith((".", ",", ";", ":"))
        and not text.rstrip().endswith("...")
    )


def _is_uppercase_heading(text: str) -> bool:
    """True for short ALL-CAPS text with at least two words."""
    return (
        text == text.upper()
        and len(text.split()) >= 2
        and len(text) <= 80
        and text[-1] not in ".,"
        and bool(re.search(r"[A-Z]", text))
        and not text.startswith(("HTTP", "URL", "ISBN"))
    )
