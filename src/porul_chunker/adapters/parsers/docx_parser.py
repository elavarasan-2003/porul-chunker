"""DOCX document parser adapter with lazy-loaded ``python-docx``."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

from porul_chunker.adapters.parsers._base import (
    HeadingTracker,
    format_markdown_table,
    import_optional_module,
    make_block_id,
    make_doc_id,
    resolve_file_path,
)
from porul_chunker.core.exceptions import DocumentParseError
from porul_chunker.core.models import Block, BlockType, DocumentIR

_HEADING_STYLE_RE = re.compile(r"^heading\s+(\d+)$", re.IGNORECASE)


def _heading_level_from_style(style_name: str | None) -> int | None:
    """Map a Word paragraph style name to a heading level, or ``None`` if not a heading."""
    if not style_name:
        return None
    cleaned = style_name.strip()
    if cleaned.lower() == "title":
        return 1
    match = _HEADING_STYLE_RE.match(cleaned)
    if match:
        return max(1, int(match.group(1)))
    return None


def _paragraph_has_image(paragraph: Any) -> bool:
    """Best-effort detection of embedded images inside a DOCX paragraph element."""
    elem = getattr(paragraph, "_element", None)
    if elem is None:
        return False
    xml = getattr(elem, "xml", "")
    if isinstance(xml, str):
        return "<w:drawing" in xml or "<a:blip" in xml or "<v:imagedata" in xml
    return False


def _iter_body_items(doc: Any) -> list[tuple[str, Any]]:
    """Yield ``('paragraph', p)`` and ``('table', t)`` in true DOCX body order."""
    paragraphs = list(getattr(doc, "paragraphs", []))
    tables = list(getattr(doc, "tables", []))

    element = getattr(doc, "element", None)
    body = getattr(element, "body", None) if element is not None else None
    if body is None:
        return [("paragraph", p) for p in paragraphs] + [("table", t) for t in tables]

    para_by_elem = {id(getattr(p, "_element", p)): p for p in paragraphs}
    table_by_elem = {id(getattr(t, "_element", t)): t for t in tables}

    ordered: list[tuple[str, Any]] = []
    for child in body:
        child_id = id(child)
        if child_id in para_by_elem:
            ordered.append(("paragraph", para_by_elem[child_id]))
        elif child_id in table_by_elem:
            ordered.append(("table", table_by_elem[child_id]))
    if ordered:
        return ordered
    return [("paragraph", p) for p in paragraphs] + [("table", t) for t in tables]


class DocxParser:
    """``DocumentParserPort`` adapter for ``.docx`` files (requires ``[docx]`` extra)."""

    @property
    def supported_extensions(self) -> tuple[str, ...]:
        """Normalized extensions handled by ``DocxParser``."""
        return (".docx",)

    def parse(self, source: Path | str, *, is_raw_text: bool = False) -> DocumentIR:
        """Parse a ``.docx`` file path into an immutable ``DocumentIR``."""
        if is_raw_text:
            raise DocumentParseError(
                "DocxParser requires a .docx file path; raw text input is not supported."
            )

        docx_mod = import_optional_module(
            "docx",
            package="python-docx",
            extra="docx",
            parser_name="DocxParser",
        )
        path = resolve_file_path(source)
        doc_id = make_doc_id("docx", str(path))

        try:
            doc = docx_mod.Document(str(path))
        except Exception as exc:
            raise DocumentParseError(f"Failed to open DOCX file {path}: {exc}") from exc

        tracker = HeadingTracker()
        blocks: list[Block] = []
        has_images = False
        pending_list_items: list[str] = []

        def add_block(
            block_type: BlockType,
            content: str,
            *,
            level: int | None = None,
            metadata: dict[str, Any] | None = None,
        ) -> None:
            blocks.append(
                Block(
                    block_id=make_block_id(doc_id, len(blocks)),
                    block_type=block_type,
                    content=content,
                    level=level,
                    heading_path=tracker.current_path,
                    metadata=metadata or {},
                )
            )

        def flush_list() -> None:
            if pending_list_items:
                add_block(BlockType.LIST, "\n".join(pending_list_items))
                pending_list_items.clear()

        for kind, item in _iter_body_items(doc):
            if kind == "paragraph":
                text = " ".join(str(getattr(item, "text", "")).split())
                style = getattr(item, "style", None)
                style_name = getattr(style, "name", None) if style is not None else None
                style_str = str(style_name) if style_name else ""
                heading_level = _heading_level_from_style(style_str)

                if heading_level is not None and text:
                    flush_list()
                    tracker.update(heading_level, text)
                    add_block(BlockType.HEADING, text, level=heading_level)
                    continue

                if style_str.lower().startswith("list") and text:
                    prefix = "1." if "number" in style_str.lower() else "-"
                    pending_list_items.append(f"{prefix} {text}")
                    continue

                flush_list()
                if text:
                    add_block(BlockType.PARAGRAPH, text)

                if _paragraph_has_image(item):
                    has_images = True
                    add_block(
                        BlockType.IMAGE_PLACEHOLDER,
                        "[Image]",
                        metadata={"source": "docx_drawing"},
                    )
            elif kind == "table":
                flush_list()
                rows = [
                    [" ".join(str(getattr(cell, "text", "")).split()) for cell in row.cells]
                    for row in getattr(item, "rows", [])
                ]
                md_table = format_markdown_table(rows)
                if md_table:
                    add_block(BlockType.TABLE, md_table)

        flush_list()

        return DocumentIR(
            doc_id=doc_id,
            source=str(path),
            format="docx",
            blocks=tuple(blocks),
            has_images=has_images,
            metadata={"is_raw_text": False},
        )
