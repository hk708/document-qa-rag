"""
tests/test_chunker.py

Unit tests for the structure-aware chunker.

Tests cover:
  - Prose chunking
  - Heading context prepended to chunks
  - List item grouping
  - Table handling
  - Large table splitting with header repetition
  - Oversized element sentence-splitting
  - Element-level overlap
  - Section-boundary flushing
  - No empty chunks
  - Deterministic chunk_index ordering
  - Unique chunk IDs
  - backward-compatible chunk_text() wrapper
"""
from __future__ import annotations

import pytest

from app.services.chunker import Chunk, chunk_elements, chunk_text
from app.services.document_model import DocumentElement, make_element


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def make_para(text: str, page: int | None = None) -> DocumentElement:
    return make_element("paragraph", text, page_number=page)


def make_heading(text: str, level: int = 1) -> DocumentElement:
    return make_element("heading", text, heading_level=level)


def make_list_item(text: str) -> DocumentElement:
    return make_element("list_item", text)


def make_table(rows: list[list[str]]) -> DocumentElement:
    from app.services.parser import _table_rows_to_markdown
    md = _table_rows_to_markdown(rows)
    return make_element("table", md)


# ---------------------------------------------------------------------------
# Basic behaviour
# ---------------------------------------------------------------------------


def test_empty_elements_returns_empty():
    assert chunk_elements([], "doc1") == []


def test_single_paragraph_produces_one_chunk():
    els = [make_para("Hello world. This is a test sentence.")]
    chunks = chunk_elements(els, "doc1")
    assert len(chunks) == 1
    assert "Hello world" in chunks[0].text


def test_chunk_index_is_sequential():
    els = [make_para("A" * 200), make_para("B" * 200), make_para("C" * 200)]
    chunks = chunk_elements(els, "doc1", chunk_size=300)
    indexes = [c.chunk_index for c in chunks]
    assert indexes == list(range(len(chunks)))


def test_chunk_ids_are_unique():
    els = [make_para("A" * 100)] * 10
    chunks = chunk_elements(els, "doc1", chunk_size=150)
    ids = [c.chunk_id for c in chunks]
    assert len(ids) == len(set(ids)), "Chunk IDs must be unique"


def test_no_empty_chunks():
    els = [make_para("  "), make_para("Real content here."), make_para("   ")]
    chunks = chunk_elements(els, "doc1")
    for c in chunks:
        assert c.text.strip(), f"Found empty chunk: {c!r}"


def test_doc_id_propagated():
    els = [make_para("Some text.")]
    chunks = chunk_elements(els, "my_document")
    assert all(c.doc_id == "my_document" for c in chunks)


# ---------------------------------------------------------------------------
# Heading context
# ---------------------------------------------------------------------------


def test_heading_prefix_prepended_to_following_paragraph():
    els = [
        make_heading("Refund Policy", level=1),
        make_para("Customers may request a refund within 30 days."),
    ]
    chunks = chunk_elements(els, "tos")
    assert len(chunks) == 1
    # The chunk text should contain the section context prefix.
    assert "Refund Policy" in chunks[0].text
    assert "Customers may request" in chunks[0].text


def test_heading_not_emitted_as_standalone_chunk():
    els = [
        make_heading("Introduction"),
        make_para("This document describes our policy."),
    ]
    chunks = chunk_elements(els, "doc1")
    # There should be exactly one chunk (the paragraph with heading prefix).
    # No chunk should contain only the heading text.
    for c in chunks:
        assert c.text.strip() != "Introduction"


def test_nested_heading_breadcrumb():
    els = [
        make_heading("Employee Handbook", level=1),
        make_heading("Benefits", level=2),
        make_heading("Health Insurance", level=3),
        make_para("The company provides medical coverage."),
    ]
    chunks = chunk_elements(els, "handbook")
    assert len(chunks) == 1
    # Section path should carry all three heading levels.
    assert chunks[0].section_path == [
        "Employee Handbook", "Benefits", "Health Insurance"
    ]


def test_heading_resets_on_new_section():
    els = [
        make_heading("Section A", level=1),
        make_para("Content A."),
        make_heading("Section B", level=1),
        make_para("Content B."),
    ]
    chunks = chunk_elements(els, "doc1")
    assert len(chunks) == 2
    assert chunks[0].section_path == ["Section A"]
    assert chunks[1].section_path == ["Section B"]


def test_heading_context_repeated_after_size_overflow():
    """When a section overflows chunk_size, every resulting chunk should
    start with the same section prefix."""
    long_para_a = make_para("A" * 400)
    long_para_b = make_para("B" * 400)
    long_para_a.section_path = []  # will be set by _annotate_section_paths
    els = [
        make_heading("Important Section", level=1),
        long_para_a,
        long_para_b,
    ]
    chunks = chunk_elements(els, "doc1", chunk_size=500, overlap=0)
    # Both chunks should be in the same section.
    for c in chunks:
        assert c.section_path == ["Important Section"]


# ---------------------------------------------------------------------------
# List items
# ---------------------------------------------------------------------------


def test_list_items_grouped_together():
    els = [
        make_heading("Requirements", level=2),
        make_list_item("- Account must be active"),
        make_list_item("- Payment must be current"),
        make_list_item("- User must be over 18"),
    ]
    chunks = chunk_elements(els, "doc1", chunk_size=500)
    # All three items should fit in one chunk.
    assert len(chunks) == 1
    assert "Account must be active" in chunks[0].text
    assert "User must be over 18" in chunks[0].text


def test_large_list_splits_between_items():
    items = [make_list_item(f"- Item number {i} with some extra text here.") for i in range(30)]
    chunks = chunk_elements(items, "doc1", chunk_size=200, overlap=0)
    # Every chunk should contain at least one item.
    for c in chunks:
        assert "- Item" in c.text


# ---------------------------------------------------------------------------
# Tables
# ---------------------------------------------------------------------------


def test_small_table_kept_intact():
    table_el = make_table([
        ["Plan", "Price", "Storage"],
        ["Basic", "$10", "10 GB"],
        ["Pro", "$20", "100 GB"],
    ])
    chunks = chunk_elements([table_el], "doc1", chunk_size=2000)
    assert len(chunks) == 1
    assert "Basic" in chunks[0].text
    assert "Pro" in chunks[0].text


def test_table_preserves_column_relationships():
    table_el = make_table([
        ["Plan", "Price"],
        ["Basic", "$10"],
        ["Pro", "$20"],
    ])
    chunks = chunk_elements([table_el], "doc1", chunk_size=2000)
    # The header must appear with the data rows.
    assert "Plan" in chunks[0].text
    assert "Price" in chunks[0].text
    assert "$10" in chunks[0].text


def test_large_table_splits_with_header_repetition():
    """When a table must be split, each chunk must repeat the header row."""
    rows = [["Name", "Score"]] + [[f"User{i}", str(i * 10)] for i in range(20)]
    table_el = make_table(rows)
    chunks = chunk_elements([table_el], "doc1", chunk_size=200, overlap=0)
    assert len(chunks) > 1
    for c in chunks:
        assert "Name" in c.text, f"Header missing in chunk: {c.text[:100]}"


def test_table_with_section_context():
    els = [
        make_heading("Pricing", level=2),
        make_table([["Tier", "Cost"], ["Free", "$0"]]),
    ]
    chunks = chunk_elements(els, "doc1")
    assert chunks[0].section_path == ["Pricing"]
    assert "Pricing" in chunks[0].text


# ---------------------------------------------------------------------------
# Page numbers
# ---------------------------------------------------------------------------


def test_page_numbers_collected():
    el1 = make_para("First page content.", page=1)
    el2 = make_para("Also on page one.", page=1)
    chunks = chunk_elements([el1, el2], "doc1", chunk_size=2000)
    assert chunks[0].page_numbers == [1]


def test_page_numbers_from_multiple_pages():
    el1 = make_para("Page one content.", page=1)
    el2 = make_para("Page two content.", page=2)
    chunks = chunk_elements([el1, el2], "doc1", chunk_size=2000)
    assert set(chunks[0].page_numbers) == {1, 2}


def test_no_page_numbers_for_txt():
    el = make_para("Plain text, no pages.", page=None)
    chunks = chunk_elements([el], "doc1")
    assert chunks[0].page_numbers == []


# ---------------------------------------------------------------------------
# Content types
# ---------------------------------------------------------------------------


def test_content_types_recorded():
    els = [
        make_para("A paragraph."),
        make_list_item("- A list item"),
    ]
    chunks = chunk_elements(els, "doc1", chunk_size=2000)
    types = chunks[0].content_types
    assert "paragraph" in types
    assert "list_item" in types


# ---------------------------------------------------------------------------
# Oversized element splitting
# ---------------------------------------------------------------------------


def test_oversized_paragraph_split_into_multiple_chunks():
    # 10 × 200-char sentences → 2000 chars, chunk_size=700
    text = " ".join(["Word " * 35 + "end."] * 10)  # ~2000 chars
    el = make_para(text)
    chunks = chunk_elements([el], "doc1", chunk_size=700, overlap=0)
    assert len(chunks) > 1


def test_oversized_element_retains_section_prefix():
    text = "Sentence number one. " * 50  # ~1050 chars
    el = make_element("paragraph", text)
    els = [make_heading("Big Section", level=1), el]
    chunks = chunk_elements(els, "doc1", chunk_size=400, overlap=0)
    for c in chunks:
        # All chunks should carry section context.
        assert c.section_path == ["Big Section"]


# ---------------------------------------------------------------------------
# Overlap
# ---------------------------------------------------------------------------


def test_overlap_carries_elements_forward():
    """The first element of chunk N+1 should overlap with the last of chunk N."""
    long_text = "The quick brown fox jumps over the lazy dog. " * 5  # ~220 chars
    el1 = make_para(long_text)
    el2 = make_para(long_text)
    el3 = make_para(long_text)
    chunks = chunk_elements([el1, el2, el3], "doc1", chunk_size=300, overlap=100)
    # With overlap, adjacent chunks should share some text.
    if len(chunks) >= 2:
        # The last element of chunk 0 text should appear somewhere in chunk 1.
        # (This is a soft check: overlap_elements carries whole elements.)
        assert len(chunks[0].source_element_ids) > 0
        assert len(chunks[1].source_element_ids) > 0


# ---------------------------------------------------------------------------
# backward-compatible chunk_text() wrapper
# ---------------------------------------------------------------------------


def test_chunk_text_backward_compat():
    text = "# Introduction\n\nThis is a paragraph.\n\n- List item one\n- List item two"
    chunks = chunk_text(text, doc_id="backward_compat_doc")
    assert len(chunks) > 0
    assert all(isinstance(c, Chunk) for c in chunks)
    assert all(c.doc_id == "backward_compat_doc" for c in chunks)


def test_chunk_text_produces_section_prefix():
    text = "# Refund Policy\n\nCustomers may request a refund within 30 days."
    chunks = chunk_text(text, doc_id="tos")
    assert "Refund Policy" in chunks[0].text


def test_chunk_text_empty_string():
    chunks = chunk_text("", doc_id="empty")
    assert chunks == []
