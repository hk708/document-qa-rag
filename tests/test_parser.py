"""
tests/test_parser.py

Unit tests for the structured document parser.

All tests run without external files.  DOCX fixtures are created in-memory
using python-docx.  PDF tests are limited to the table-helper functions
since generating a pdfplumber-compatible PDF in-memory requires a PDF writer
dependency that is not in requirements.txt.
"""
from __future__ import annotations

import io
from pathlib import Path

import pytest
from docx import Document as DocxDocument
from docx.oxml.ns import qn

from app.services.document_model import ElementType
from app.services.parser import (
    _classify_txt_line,
    _group_into_blocks,
    _is_list_item,
    _is_pipe_row,
    _is_uppercase_heading,
    _split_pipe_row,
    _table_rows_to_markdown,
    elements_to_plain_text,
    parse_txt_string,
)


# ---------------------------------------------------------------------------
# _group_into_blocks
# ---------------------------------------------------------------------------


def test_group_into_blocks_single_paragraph():
    lines = ["Hello world", "second line"]
    blocks = _group_into_blocks(lines)
    assert blocks == [["Hello world", "second line"]]


def test_group_into_blocks_multiple_paragraphs():
    lines = ["Para 1", "", "Para 2 line A", "Para 2 line B"]
    blocks = _group_into_blocks(lines)
    assert blocks == [["Para 1"], ["Para 2 line A", "Para 2 line B"]]


def test_group_into_blocks_empty_input():
    assert _group_into_blocks([]) == []


def test_group_into_blocks_only_blank_lines():
    assert _group_into_blocks(["", "", ""]) == []


# ---------------------------------------------------------------------------
# _is_list_item
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("text", [
    "- first item",
    "* bullet",
    "• unicode bullet",
    "– dash item",
    "1. numbered",
    "2) numbered paren",
    "10. multi-digit",
])
def test_is_list_item_true(text):
    assert _is_list_item(text), f"Expected list item: {text!r}"


@pytest.mark.parametrize("text", [
    "Normal sentence.",
    "HEADING",
    "Key: Value",
    "https://example.com",
])
def test_is_list_item_false(text):
    assert not _is_list_item(text), f"Expected NOT list item: {text!r}"


# ---------------------------------------------------------------------------
# _is_uppercase_heading
# ---------------------------------------------------------------------------


def test_uppercase_heading_true():
    assert _is_uppercase_heading("EMPLOYEE HANDBOOK")


def test_uppercase_heading_false_sentence():
    assert not _is_uppercase_heading("This is a normal sentence.")


def test_uppercase_heading_false_single_word():
    assert not _is_uppercase_heading("SINGLE")


def test_uppercase_heading_false_url():
    assert not _is_uppercase_heading("HTTP RESPONSE")


# ---------------------------------------------------------------------------
# _is_pipe_row / _split_pipe_row
# ---------------------------------------------------------------------------


def test_is_pipe_row_true():
    assert _is_pipe_row("| Col A | Col B | Col C |")


def test_is_pipe_row_false():
    assert not _is_pipe_row("No pipes here")


def test_split_pipe_row_leading_trailing():
    row = "| Plan | Price | Storage |"
    assert _split_pipe_row(row) == ["Plan", "Price", "Storage"]


def test_split_pipe_row_no_surrounding_pipes():
    row = "Plan | Price | Storage"
    assert _split_pipe_row(row) == ["Plan", "Price", "Storage"]


# ---------------------------------------------------------------------------
# _table_rows_to_markdown
# ---------------------------------------------------------------------------


def test_table_rows_to_markdown_basic():
    rows = [["Plan", "Price"], ["Basic", "$10"], ["Pro", "$20"]]
    md = _table_rows_to_markdown(rows)
    lines = md.splitlines()
    assert lines[0] == "| Plan | Price |"
    assert lines[1] == "| --- | --- |"
    assert lines[2] == "| Basic | $10 |"
    assert lines[3] == "| Pro | $20 |"


def test_table_rows_to_markdown_empty():
    assert _table_rows_to_markdown([]) == ""


def test_table_rows_to_markdown_ragged_rows():
    rows = [["A", "B", "C"], ["X"]]
    md = _table_rows_to_markdown(rows)
    # Should pad the short row to 3 columns.
    assert md.count("|") > 0
    assert "X |  |  |" in md


# ---------------------------------------------------------------------------
# parse_txt_string — basic classification
# ---------------------------------------------------------------------------


def test_parse_txt_markdown_heading():
    elements = parse_txt_string("# Introduction\n\nSome paragraph text.")
    types = [e.element_type for e in elements]
    assert "heading" in types
    assert "paragraph" in types


def test_parse_txt_heading_level():
    elements = parse_txt_string("## Section Two")
    headings = [e for e in elements if e.element_type == "heading"]
    assert headings[0].heading_level == 2


def test_parse_txt_list_items():
    text = "- item one\n- item two\n- item three"
    elements = parse_txt_string(text)
    list_items = [e for e in elements if e.element_type == "list_item"]
    assert len(list_items) == 3


def test_parse_txt_numbered_list():
    text = "1. First step\n2. Second step"
    elements = parse_txt_string(text)
    list_items = [e for e in elements if e.element_type == "list_item"]
    assert len(list_items) == 2


def test_parse_txt_pipe_table():
    text = "| Plan | Price |\n| --- | --- |\n| Basic | $10 |\n| Pro | $20 |"
    elements = parse_txt_string(text)
    tables = [e for e in elements if e.element_type == "table"]
    assert len(tables) == 1
    assert "Basic" in tables[0].text
    assert "Pro" in tables[0].text


def test_parse_txt_key_value():
    text = "Name: Alice\nAge: 30"
    elements = parse_txt_string(text)
    kvs = [e for e in elements if e.element_type == "key_value"]
    assert len(kvs) == 2


def test_parse_txt_url():
    text = "https://example.com/refunds"
    elements = parse_txt_string(text)
    links = [e for e in elements if e.element_type == "link"]
    assert len(links) == 1


def test_parse_txt_uppercase_heading():
    elements = parse_txt_string("REFUND POLICY\n\nCustomers may request a refund.")
    headings = [e for e in elements if e.element_type == "heading"]
    assert any("REFUND POLICY" in h.text for h in headings)


def test_parse_txt_paragraph_default():
    elements = parse_txt_string("This is a regular sentence about nothing special.")
    assert elements[0].element_type == "paragraph"


def test_parse_txt_empty_string():
    elements = parse_txt_string("")
    assert elements == []


def test_parse_txt_only_whitespace():
    elements = parse_txt_string("   \n\n   ")
    assert elements == []


def test_parse_txt_mixed_document():
    text = (
        "# Employee Handbook\n\n"
        "## Benefits\n\n"
        "The company provides health insurance.\n\n"
        "### Eligibility\n\n"
        "- You must be full-time\n"
        "- Employment > 90 days\n\n"
        "| Tier | Cost |\n"
        "| --- | --- |\n"
        "| Basic | $50 |\n"
        "| Premium | $120 |\n"
    )
    elements = parse_txt_string(text)
    types = [e.element_type for e in elements]
    assert "heading" in types
    assert "paragraph" in types
    assert "list_item" in types
    assert "table" in types


# ---------------------------------------------------------------------------
# elements_to_plain_text
# ---------------------------------------------------------------------------


def test_elements_to_plain_text_roundtrip():
    elements = parse_txt_string("Hello world.\n\nSecond paragraph.")
    plain = elements_to_plain_text(elements)
    assert "Hello world" in plain
    assert "Second paragraph" in plain


# ---------------------------------------------------------------------------
# DOCX parsing — in-memory fixtures
# ---------------------------------------------------------------------------


def _make_docx_bytes(paragraphs: list[tuple[str, str]]) -> bytes:
    """Create a minimal DOCX in memory.

    Args:
        paragraphs: List of (style_name, text) tuples.

    Returns:
        Raw bytes of the .docx file.
    """
    doc = DocxDocument()
    for style_name, text in paragraphs:
        para = doc.add_paragraph(text)
        try:
            para.style = doc.styles[style_name]
        except KeyError:
            pass  # Use default style if named style not available.
    buf = io.BytesIO()
    doc.save(buf)
    return buf.getvalue()


def test_docx_heading_detection(tmp_path):
    """Heading 1 paragraphs should be classified as 'heading' with level 1."""
    from app.services.parser import parse_document

    content = _make_docx_bytes([
        ("Heading 1", "Introduction"),
        ("Normal", "This is a paragraph."),
    ])
    docx_path = tmp_path / "test.docx"
    docx_path.write_bytes(content)

    elements = parse_document(docx_path)
    headings = [e for e in elements if e.element_type == "heading"]
    assert any(e.text == "Introduction" for e in headings)


def test_docx_paragraph_detection(tmp_path):
    from app.services.parser import parse_document

    content = _make_docx_bytes([("Normal", "Regular paragraph text.")])
    docx_path = tmp_path / "test.docx"
    docx_path.write_bytes(content)

    elements = parse_document(docx_path)
    paragraphs = [e for e in elements if e.element_type == "paragraph"]
    assert any(e.text == "Regular paragraph text." for e in paragraphs)


def test_docx_table_detection(tmp_path):
    """Tables in DOCX should be extracted as Markdown table elements."""
    from app.services.parser import parse_document

    doc = DocxDocument()
    doc.add_paragraph("Before table", style="Normal")
    table = doc.add_table(rows=2, cols=2)
    table.cell(0, 0).text = "Name"
    table.cell(0, 1).text = "Score"
    table.cell(1, 0).text = "Alice"
    table.cell(1, 1).text = "95"
    doc.add_paragraph("After table", style="Normal")

    buf = io.BytesIO()
    doc.save(buf)
    docx_path = tmp_path / "test.docx"
    docx_path.write_bytes(buf.getvalue())

    elements = parse_document(docx_path)
    tables = [e for e in elements if e.element_type == "table"]
    assert len(tables) >= 1
    assert "Alice" in tables[0].text
    assert "Score" in tables[0].text


def test_docx_table_order_preserved(tmp_path):
    """Tables should appear between surrounding paragraphs, not at the end."""
    from app.services.parser import parse_document

    doc = DocxDocument()
    doc.add_paragraph("Before", style="Normal")
    table = doc.add_table(rows=1, cols=2)
    table.cell(0, 0).text = "X"
    table.cell(0, 1).text = "Y"
    doc.add_paragraph("After", style="Normal")

    buf = io.BytesIO()
    doc.save(buf)
    docx_path = tmp_path / "test.docx"
    docx_path.write_bytes(buf.getvalue())

    elements = parse_document(docx_path)
    types = [e.element_type for e in elements]
    # Table must appear between two paragraphs, not at the end.
    table_idx = types.index("table")
    assert table_idx > 0, "Table should not be first element"
    assert table_idx < len(types) - 1, "Table should not be last element"


def test_parse_document_unsupported_extension(tmp_path):
    from app.services.parser import parse_document

    bad_file = tmp_path / "file.xyz"
    bad_file.write_text("content")
    with pytest.raises(ValueError, match="Unsupported file type"):
        parse_document(bad_file)


def test_parse_document_txt_file(tmp_path):
    from app.services.parser import parse_document

    txt_file = tmp_path / "doc.txt"
    txt_file.write_text("# Heading\n\nSome text.", encoding="utf-8")
    elements = parse_document(txt_file)
    assert any(e.element_type == "heading" for e in elements)
    assert any(e.element_type == "paragraph" for e in elements)
