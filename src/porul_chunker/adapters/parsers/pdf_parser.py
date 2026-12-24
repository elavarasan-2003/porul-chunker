"""PDF document parser adapter with lazy-loaded ``pymupdf4llm``."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

from porul_chunker.adapters.parsers._base import (
    HeadingTracker,
    import_optional_module,
    make_block_id,
    make_doc_id,
    resolve_file_path,
)
from porul_chunker.adapters.parsers.markdown_parser import parse_markdown_blocks
from porul_chunker.core.exceptions import DocumentParseError
from porul_chunker.core.models import Block, BlockType, DocumentIR

_PAGE_INDEX_RE = re.compile(r"^\d+$")


def _extract_page_number(page_chunk: dict[str, Any], fallback_index: int) -> int:
    """Resolve 1-indexed page number from a ``pymupdf4llm`` page chunk dict."""
    metadata = page_chunk.get("metadata")
    if isinstance(metadata, dict):
        raw_page = metadata.get("page")
        if isinstance(raw_page, int) and not isinstance(raw_page, bool) and raw_page >= 1:
            return raw_page
        if isinstance(raw_page, str) and _PAGE_INDEX_RE.match(raw_page.strip()):
            parsed = int(raw_page.strip())
            if parsed >= 1:
                return parsed
    raw_top_page = page_chunk.get("page_number")
    if isinstance(raw_top_page, int) and not isinstance(raw_top_page, bool) and raw_top_page >= 1:
        return raw_top_page
    return fallback_index


def _safe_image_metadata(image_entry: Any) -> dict[str, Any]:
    """Extract JSON-safe metadata from an arbitrary ``pymupdf4llm`` image entry."""
    if not isinstance(image_entry, dict):
        return {"raw": str(image_entry)}
    safe: dict[str, Any] = {}
    for key in ("number", "xref", "width", "height", "ext", "bbox", "colorspace"):
        if key in image_entry:
            val = image_entry[key]
            if isinstance(val, str | int | float | bool) or val is None:
                safe[key] = val
            elif isinstance(val, list | tuple):
                safe[key] = [
                    item
                    for item in val
                    if isinstance(item, str | int | float | bool) or item is None
                ]
    return safe


class PdfParser:
    """``DocumentParserPort`` adapter for digital PDFs (requires ``[pdf]`` extra)."""

    @property
    def supported_extensions(self) -> tuple[str, ...]:
        """Normalized extensions handled by ``PdfParser``."""
        return (".pdf",)

    def parse(self, source: Path | str, *, is_raw_text: bool = False) -> DocumentIR:
        """Parse a digital PDF file into an immutable ``DocumentIR``."""
        if is_raw_text:
            raise DocumentParseError(
                "PdfParser requires a .pdf file path; raw text input is not supported."
            )

        pymupdf4llm_mod = import_optional_module(
            "pymupdf4llm",
            package="pymupdf4llm",
            extra="pdf",
            parser_name="PdfParser",
        )
        path = resolve_file_path(source)
        doc_id = make_doc_id("pdf", str(path))

        try:
            raw_result = pymupdf4llm_mod.to_markdown(str(path), page_chunks=True)
        except Exception as exc:
            raise DocumentParseError(f"Failed to parse PDF file {path}: {exc}") from exc

        tracker = HeadingTracker()
        blocks: list[Block] = []
        has_images = False
        block_index = 0

        if isinstance(raw_result, str):
            page_blocks, md_has_images, block_index = parse_markdown_blocks(
                raw_result,
                doc_id=doc_id,
                heading_tracker=tracker,
                start_block_index=block_index,
                page_number=1,
            )
            blocks.extend(page_blocks)
            has_images = md_has_images
            page_count = 1
        elif isinstance(raw_result, list):
            page_count = len(raw_result)
            for idx, page_chunk in enumerate(raw_result, start=1):
                if not isinstance(page_chunk, dict):
                    continue
                page_num = _extract_page_number(page_chunk, idx)
                page_text = str(page_chunk.get("text") or "")

                page_blocks, md_has_images, block_index = parse_markdown_blocks(
                    page_text,
                    doc_id=doc_id,
                    heading_tracker=tracker,
                    start_block_index=block_index,
                    page_number=page_num,
                )
                blocks.extend(page_blocks)
                if md_has_images:
                    has_images = True

                raw_images = page_chunk.get("images")
                if isinstance(raw_images, list | tuple) and len(raw_images) > 0:
                    has_images = True
                    already_has_placeholder = any(
                        b.block_type == BlockType.IMAGE_PLACEHOLDER for b in page_blocks
                    )
                    if not already_has_placeholder:
                        for img_idx, img_entry in enumerate(raw_images, start=1):
                            blocks.append(
                                Block(
                                    block_id=make_block_id(doc_id, block_index),
                                    block_type=BlockType.IMAGE_PLACEHOLDER,
                                    content=f"[Image {img_idx} on page {page_num}]",
                                    heading_path=tracker.current_path,
                                    page_number=page_num,
                                    metadata=_safe_image_metadata(img_entry),
                                )
                            )
                            block_index += 1
        else:
            raise DocumentParseError(
                f"Unexpected return type from pymupdf4llm.to_markdown: {type(raw_result).__name__}"
            )

        return DocumentIR(
            doc_id=doc_id,
            source=str(path),
            format="pdf",
            blocks=tuple(blocks),
            has_images=has_images,
            metadata={"is_raw_text": False, "page_count": page_count},
        )
