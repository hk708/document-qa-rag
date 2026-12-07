"""
document_model.py — Normalized intermediate representation for parsed documents.

DocumentElement is the bridge between raw file bytes and retrieval-ready chunks.
Parsers produce elements; the chunker consumes them.

Using a typed intermediate representation instead of a plain string means:
  - Headings, lists, and tables carry semantic labels through the pipeline.
  - The chunker can attach heading context to each chunk automatically.
  - Page numbers, section hierarchy, and element type flow to FAISS metadata
    without any post-hoc guessing.
"""
from __future__ import annotations

import uuid
from dataclasses import dataclass, field
from typing import Any, Literal

ElementType = Literal[
    "title",
    "heading",
    "paragraph",
    "list_item",
    "table",
    "key_value",
    "link",
    "caption",
]


@dataclass
class DocumentElement:
    """One structural unit extracted from a document.

    Attributes:
        element_id:    Unique identifier for this element within the document.
        element_type:  Semantic category — heading, paragraph, table, etc.
        text:          Normalized plain text.  For tables, a Markdown string
                       that preserves column/row relationships.
        page_number:   1-based page number from the source file, or None when
                       the format has no page concept (e.g. plain TXT).
        heading_level: 1 for H1, 2 for H2, etc.  Only set when element_type
                       is "heading" or "title".
        section_path:  The heading breadcrumb active when this element was
                       parsed, e.g. ["Benefits", "Health Insurance"].
                       Populated by the chunker before building chunk text.
        metadata:      Format-specific extras (e.g. DOCX style name).
    """

    element_id: str
    element_type: ElementType
    text: str
    page_number: int | None = None
    heading_level: int | None = None
    section_path: list[str] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)


def make_element(
    element_type: ElementType,
    text: str,
    page_number: int | None = None,
    heading_level: int | None = None,
    section_path: list[str] | None = None,
    **kwargs: Any,
) -> DocumentElement:
    """Convenience factory that auto-generates a unique element_id.

    Extra keyword arguments are stored in DocumentElement.metadata.
    """
    return DocumentElement(
        element_id=str(uuid.uuid4()),
        element_type=element_type,
        text=text.strip(),
        page_number=page_number,
        heading_level=heading_level,
        section_path=section_path or [],
        metadata=kwargs,
    )
