"""
chunker.py — Structure-aware chunker for the RAG pipeline.

Instead of splitting a flat string on punctuation, the chunker works on
DocumentElement objects produced by parser.py.  This preserves semantic
units (headings, lists, tables, paragraphs) and attaches the active
section heading as context to every chunk.

Key design decisions:

  Heading context
    Headings are NOT emitted as standalone chunks.  The active section path
    (all ancestor headings) is prepended to each chunk as a brief prefix:
      "Section: Benefits > Health Insurance\n\nEmployees become eligible..."
    This makes every chunk self-contained for retrieval.

  List items
    Adjacent list items are grouped together while they fit in the chunk
    budget, keeping the list heading as prefix context.

  Tables
    Tables are kept intact when they fit.  Oversized tables are split between
    rows; the header row is repeated at the start of each resulting segment.

  Overlap
    Element-level overlap: when a chunk fills up, the last few elements are
    carried into the next chunk rather than copying raw character tails.
    This avoids the arbitrary mid-sentence fragment starts produced by the
    old character-based overlap strategy.

  chunk_size is measured in characters.
  1 token ≈ 4 characters, so the default 700 chars ≈ 175 tokens — safely
  within all-MiniLM-L6-v2's 256-token context window.
"""

from __future__ import annotations

import re
import uuid
from dataclasses import dataclass, field

from app.services.document_model import DocumentElement


# ---------------------------------------------------------------------------
# Chunk model
# ---------------------------------------------------------------------------


@dataclass
class Chunk:
    """A retrieval-ready segment of a document.

    Attributes:
        chunk_id:           Unique UUID for this chunk.
        doc_id:             Document this chunk belongs to.
        text:               The text that is embedded and shown to the LLM.
                            Includes a section-context prefix when available.
        chunk_index:        0-based position within the document.
        page_numbers:       Sorted list of source page numbers (empty for TXT).
        section_path:       Active heading breadcrumb, e.g.
                            ["Benefits", "Health Insurance"].
        content_types:      Deduplicated element types in this chunk.
        source_element_ids: IDs of the DocumentElements that contributed.
    """

    chunk_id: str
    doc_id: str
    text: str
    chunk_index: int
    page_numbers: list[int] = field(default_factory=list)
    section_path: list[str] = field(default_factory=list)
    content_types: list[str] = field(default_factory=list)
    source_element_ids: list[str] = field(default_factory=list)


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


def chunk_elements(
    elements: list[DocumentElement],
    doc_id: str,
    chunk_size: int = 700,
    overlap: int = 120,
) -> list[Chunk]:
    """Convert a list of DocumentElements into retrieval-ready Chunks.

    Args:
        elements:   Structured elements from parser.parse_document().
        doc_id:     Document identifier matching what upload.py assigns.
        chunk_size: Soft character ceiling per chunk.
        overlap:    Approximate overlap budget in characters, satisfied by
                    carrying the last few elements into the next chunk.

    Returns:
        Ordered, non-empty list of Chunk objects.
    """
    if not elements:
        return []
    _annotate_section_paths(elements)
    return _Chunker(doc_id, chunk_size, overlap).run(elements)


def chunk_text(
    text: str,
    doc_id: str,
    chunk_size: int = 700,
    overlap: int = 120,
) -> list[Chunk]:
    """Backward-compatible entry point that accepts a plain text string.

    Internally parses the string as TXT to produce DocumentElements, then
    calls chunk_elements().

    Use this when you have pre-extracted text rather than a file path — for
    example in the eval pipeline and experiments.py.  For new upload code,
    prefer:  parser.parse_document(path) → chunk_elements(elements, doc_id)
    """
    from app.services.parser import parse_txt_string

    elements = parse_txt_string(text)
    return chunk_elements(elements, doc_id, chunk_size=chunk_size, overlap=overlap)


# ---------------------------------------------------------------------------
# Section path annotation
# ---------------------------------------------------------------------------


def _annotate_section_paths(elements: list[DocumentElement]) -> None:
    """Populate section_path on each element from the preceding headings.

    Mutates elements in-place.  After this call every non-heading element
    has section_path set to the breadcrumb of headings that enclose it.
    """
    stack: list[tuple[int, str]] = []  # (heading_level, heading_text)

    for el in elements:
        if el.element_type in ("heading", "title"):
            level = el.heading_level or 1
            while stack and stack[-1][0] >= level:
                stack.pop()
            stack.append((level, el.text))
            el.section_path = [txt for _, txt in stack]
        else:
            el.section_path = [txt for _, txt in stack]


# ---------------------------------------------------------------------------
# Chunker
# ---------------------------------------------------------------------------


class _Chunker:
    def __init__(self, doc_id: str, chunk_size: int, overlap: int) -> None:
        self._doc_id = doc_id
        self._chunk_size = chunk_size
        self._overlap = overlap
        self._chunks: list[Chunk] = []
        self._index = 0
        self._buffer: list[DocumentElement] = []
        self._buffer_len = 0

    # ------------------------------------------------------------------
    # Main loop
    # ------------------------------------------------------------------

    def run(self, elements: list[DocumentElement]) -> list[Chunk]:
        for el in elements:
            if el.element_type in ("heading", "title"):
                # Flush at heading boundaries so sections produce clean chunks.
                if self._buffer:
                    self._flush()
                continue

            el_len = len(el.text)

            if el.element_type == "table":
                self._handle_table(el)
            elif el_len > self._chunk_size:
                # Single element too large — flush buffer, then sentence-split.
                if self._buffer:
                    self._flush()
                self._split_large_element(el)
            elif self._buffer and self._buffer_len + el_len > self._chunk_size:
                self._flush(apply_overlap=True)
                self._buffer.append(el)
                self._buffer_len += el_len
            else:
                self._buffer.append(el)
                self._buffer_len += el_len

        if self._buffer:
            self._flush()

        return self._chunks

    # ------------------------------------------------------------------
    # Table handling
    # ------------------------------------------------------------------

    def _handle_table(self, el: DocumentElement) -> None:
        table_len = len(el.text)
        if table_len <= self._chunk_size:
            if self._buffer and self._buffer_len + table_len > self._chunk_size:
                self._flush()
            self._buffer.append(el)
            self._buffer_len += table_len
        else:
            if self._buffer:
                self._flush()
            self._split_large_table(el)

    def _split_large_table(self, el: DocumentElement) -> None:
        """Split a table exceeding chunk_size by grouping its rows."""
        lines = el.text.strip().splitlines()
        if len(lines) < 2:
            self._emit_from_elements([el])
            return

        header_line = lines[0]
        has_sep = len(lines) > 1 and bool(re.match(r"^\|[-| :]+\|$", lines[1]))
        sep_line = lines[1] if has_sep else None
        data_rows = lines[2 if has_sep else 1 :]

        current_rows: list[str] = []
        for row_line in data_rows:
            test = self._table_chunk_text(
                header_line, sep_line, current_rows + [row_line], el.section_path
            )
            if len(test) > self._chunk_size and current_rows:
                text = self._table_chunk_text(
                    header_line, sep_line, current_rows, el.section_path
                )
                self._emit_text(text, [el])
                current_rows = [row_line]
            else:
                current_rows.append(row_line)

        if current_rows:
            text = self._table_chunk_text(
                header_line, sep_line, current_rows, el.section_path
            )
            self._emit_text(text, [el])

    @staticmethod
    def _table_chunk_text(
        header: str,
        sep: str | None,
        rows: list[str],
        section_path: list[str],
    ) -> str:
        prefix = _section_prefix(section_path)
        table_lines = [header] + ([sep] if sep else []) + rows
        body = "\n".join(table_lines)
        return f"{prefix}Table:\n{body}" if prefix else f"Table:\n{body}"

    # ------------------------------------------------------------------
    # Buffer → Chunk
    # ------------------------------------------------------------------

    def _flush(self, apply_overlap: bool = False) -> None:
        if not self._buffer:
            return
        self._emit_from_elements(self._buffer)
        if apply_overlap and self._overlap > 0:
            overlap_els = _pick_overlap_elements(self._buffer, self._overlap)
            self._buffer = overlap_els
            self._buffer_len = sum(len(e.text) for e in overlap_els)
        else:
            self._buffer = []
            self._buffer_len = 0

    def _emit_from_elements(self, elements: list[DocumentElement]) -> None:
        text = _assemble_chunk_text(elements)
        if not text.strip():
            return
        pages = sorted({e.page_number for e in elements if e.page_number is not None})
        section_path = elements[0].section_path if elements else []
        content_types = list(dict.fromkeys(e.element_type for e in elements))
        el_ids = [e.element_id for e in elements]
        self._chunks.append(
            Chunk(
                chunk_id=str(uuid.uuid4()),
                doc_id=self._doc_id,
                text=text,
                chunk_index=self._index,
                page_numbers=pages,
                section_path=section_path,
                content_types=content_types,
                source_element_ids=el_ids,
            )
        )
        self._index += 1

    def _emit_text(
        self, text: str, source_elements: list[DocumentElement]
    ) -> None:
        if not text.strip():
            return
        pages = sorted(
            {e.page_number for e in source_elements if e.page_number is not None}
        )
        section_path = source_elements[0].section_path if source_elements else []
        content_types = list(
            dict.fromkeys(e.element_type for e in source_elements)
        )
        el_ids = [e.element_id for e in source_elements]
        self._chunks.append(
            Chunk(
                chunk_id=str(uuid.uuid4()),
                doc_id=self._doc_id,
                text=text,
                chunk_index=self._index,
                page_numbers=pages,
                section_path=section_path,
                content_types=content_types,
                source_element_ids=el_ids,
            )
        )
        self._index += 1

    # ------------------------------------------------------------------
    # Oversized element splitting
    # ------------------------------------------------------------------

    def _split_large_element(self, el: DocumentElement) -> None:
        """Split a single element larger than chunk_size using sentences."""
        sentences = _split_sentences(el.text)
        current = ""
        for sentence in sentences:
            if current and len(current) + len(sentence) > self._chunk_size:
                text = _section_prefix(el.section_path) + current.strip()
                self._emit_text(text, [el])
                # Sentence-level overlap: carry the last sentence forward.
                overlap_sent = _last_sentence_within_budget(current, self._overlap)
                current = (
                    (overlap_sent + " " + sentence).strip()
                    if overlap_sent
                    else sentence
                )
            else:
                current = (current + " " + sentence).strip()
        if current.strip():
            self._emit_text(_section_prefix(el.section_path) + current.strip(), [el])


# ---------------------------------------------------------------------------
# Text assembly helpers
# ---------------------------------------------------------------------------


def _assemble_chunk_text(elements: list[DocumentElement]) -> str:
    """Build embedding text for a group of elements with a section prefix."""
    if not elements:
        return ""
    prefix = _section_prefix(elements[0].section_path)
    body = "\n".join(el.text for el in elements)
    return f"{prefix}{body}" if prefix else body


def _section_prefix(section_path: list[str]) -> str:
    """Return 'Section: A > B\n\n' or empty string."""
    if not section_path:
        return ""
    return "Section: " + " > ".join(section_path) + "\n\n"


def _pick_overlap_elements(
    elements: list[DocumentElement], budget: int
) -> list[DocumentElement]:
    """Return the tail elements that together fit within the overlap budget."""
    selected: list[DocumentElement] = []
    total = 0
    for el in reversed(elements):
        el_len = len(el.text)
        if total + el_len > budget:
            break
        selected.insert(0, el)
        total += el_len
    return selected


def _split_sentences(text: str) -> list[str]:
    parts = re.split(r"(?<=[.!?])\s+", text.strip())
    return [p for p in parts if p.strip()]


def _last_sentence_within_budget(text: str, budget: int) -> str:
    """Accumulate sentences from the end until the overlap budget is met."""
    sentences = _split_sentences(text)
    if not sentences:
        return ""
    selected: list[str] = []
    total = 0
    for sent in reversed(sentences):
        if total + len(sent) > budget and selected:
            break
        selected.insert(0, sent)
        total += len(sent)
        if total >= budget:
            break
    return " ".join(selected)
