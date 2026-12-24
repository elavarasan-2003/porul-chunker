"""Markdown document parser adapter backed by ``markdown-it-py``."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

from markdown_it import MarkdownIt
from markdown_it.token import Token

from porul_chunker.adapters.parsers._base import (
    HeadingTracker,
    make_block_id,
    make_doc_id,
    read_utf8_text,
)
from porul_chunker.core.exceptions import DocumentParseError
from porul_chunker.core.models import Block, BlockType, DocumentIR

_YAML_DELIM_RE = re.compile(r"^---\s*$")
_YAML_CLOSE_RE = re.compile(r"^(?:---|\.\.\.)\s*$")
_HTML_IMG_RE = re.compile(r"<img\b", re.IGNORECASE)


def _strip_yaml_frontmatter(text: str) -> tuple[str, str | None]:
    """Strip leading YAML frontmatter delimited by ``---`` lines, if present."""
    normalized = text.lstrip("\ufeff").replace("\r\n", "\n").replace("\r", "\n")
    lines = normalized.split("\n")
    if not lines or not _YAML_DELIM_RE.match(lines[0]):
        return normalized, None

    for idx in range(1, len(lines)):
        if _YAML_CLOSE_RE.match(lines[idx]):
            frontmatter = "\n".join(lines[1:idx]).strip()
            body = "\n".join(lines[idx + 1 :])
            return body, frontmatter
    return normalized, None


def _extract_inline_text(token: Token) -> str:
    """Extract clean readable text from an inline token."""
    if not token.children:
        return " ".join(token.content.split())

    parts: list[str] = []
    for child in token.children:
        if child.type in {"text", "code_inline"}:
            parts.append(child.content)
        elif child.type in {"softbreak", "hardbreak"}:
            parts.append(" ")
        elif child.type == "image" and child.content:
            parts.append(child.content)
    text = " ".join("".join(parts).split())
    return text if text else " ".join(token.content.split())


def _find_matching_close(tokens: list[Token], start_index: int) -> int:
    """Find the closing token index matching the opening token at ``start_index``."""
    target_level = tokens[start_index].level
    for idx in range(start_index + 1, len(tokens)):
        if tokens[idx].level == target_level and tokens[idx].nesting == -1:
            return idx
    return start_index


def _slice_source(lines: list[str], token_map: list[int] | None) -> str:
    """Slice source lines using ``token.map`` inclusive-start / exclusive-end bounds."""
    if not token_map or len(token_map) < 2:
        return ""
    start, end = token_map[0], token_map[1]
    return "\n".join(lines[start:end]).strip()


def _extract_sole_image(inline_token: Token) -> tuple[str, str] | None:
    """Return ``(alt, src)`` when an inline token represents a standalone image."""
    if not inline_token.children:
        return None
    meaningful = [
        child
        for child in inline_token.children
        if not (child.type in {"text", "softbreak", "hardbreak"} and not child.content.strip())
    ]
    if len(meaningful) == 1 and meaningful[0].type == "image":
        img = meaningful[0]
        src = str(img.attrGet("src") or "")
        alt = img.content.strip()
        return alt, src
    return None


def _contains_image(tokens: list[Token], start_index: int, end_index: int) -> bool:
    """Return True if any inline child token in the range is an image."""
    for idx in range(start_index, end_index + 1):
        children = tokens[idx].children
        if children and any(child.type == "image" for child in children):
            return True
    return False


def parse_markdown_blocks(
    markdown_text: str,
    *,
    doc_id: str,
    heading_tracker: HeadingTracker | None = None,
    start_block_index: int = 0,
    page_number: int | None = None,
) -> tuple[list[Block], bool, int]:
    """Parse Markdown body text into ``Block`` instances with heading tracking.

    Returns ``(blocks, has_images, next_block_index)``.
    """
    tracker = heading_tracker if heading_tracker is not None else HeadingTracker()
    md = MarkdownIt("commonmark").enable("table")
    tokens = md.parse(markdown_text)
    lines = markdown_text.split("\n")

    blocks: list[Block] = []
    has_images = False
    block_index = start_block_index

    def add_block(
        block_type: BlockType,
        content: str,
        *,
        level: int | None = None,
        language: str | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> None:
        nonlocal block_index
        blocks.append(
            Block(
                block_id=make_block_id(doc_id, block_index),
                block_type=block_type,
                content=content,
                level=level,
                heading_path=tracker.current_path,
                page_number=page_number,
                language=language,
                metadata=metadata or {},
            )
        )
        block_index += 1

    idx = 0
    while idx < len(tokens):
        token = tokens[idx]

        if token.type == "heading_open":
            close_idx = _find_matching_close(tokens, idx)
            level = int(token.tag[1:])
            heading_text = ""
            if idx + 1 < close_idx and tokens[idx + 1].type == "inline":
                heading_text = _extract_inline_text(tokens[idx + 1])
            if heading_text:
                tracker.update(level, heading_text)
                add_block(BlockType.HEADING, heading_text, level=level)
            idx = close_idx + 1
            continue

        if token.type == "fence":
            info_parts = token.info.strip().split() if token.info else []
            language = info_parts[0] if info_parts else None
            content = _slice_source(lines, token.map)
            if not content:
                info = token.info.strip() if token.info else ""
                body = token.content.rstrip("\n")
                content = f"{token.markup}{info}\n{body}\n{token.markup}"
            add_block(BlockType.CODE, content, language=language)
            idx += 1
            continue

        if token.type == "code_block":
            content = token.content.rstrip("\n")
            if content:
                add_block(BlockType.CODE, content, language=None)
            idx += 1
            continue

        if token.type == "table_open":
            close_idx = _find_matching_close(tokens, idx)
            content = _slice_source(lines, token.map)
            if content:
                add_block(BlockType.TABLE, content)
            idx = close_idx + 1
            continue

        if token.type in {"bullet_list_open", "ordered_list_open"}:
            close_idx = _find_matching_close(tokens, idx)
            if _contains_image(tokens, idx, close_idx):
                has_images = True
            content = _slice_source(lines, token.map)
            if content:
                add_block(BlockType.LIST, content)
            idx = close_idx + 1
            continue

        if token.type == "blockquote_open":
            close_idx = _find_matching_close(tokens, idx)
            if _contains_image(tokens, idx, close_idx):
                has_images = True
            content = _slice_source(lines, token.map)
            if content:
                add_block(BlockType.PARAGRAPH, content, metadata={"blockquote": True})
            idx = close_idx + 1
            continue

        if token.type == "paragraph_open":
            close_idx = _find_matching_close(tokens, idx)
            inline = tokens[idx + 1] if idx + 1 < close_idx else None
            if inline is not None and inline.type == "inline":
                sole_img = _extract_sole_image(inline)
                if sole_img is not None:
                    alt, src = sole_img
                    has_images = True
                    label = alt or src or "image"
                    add_block(
                        BlockType.IMAGE_PLACEHOLDER,
                        f"[Image: {label}]",
                        metadata={"alt": alt, "src": src},
                    )
                    idx = close_idx + 1
                    continue
                if _contains_image(tokens, idx, close_idx):
                    has_images = True

            content = _slice_source(lines, token.map)
            if not content and inline is not None:
                content = inline.content.strip()
            if content:
                add_block(BlockType.PARAGRAPH, content)
            idx = close_idx + 1
            continue

        if token.type == "html_block":
            content = token.content.strip()
            if content:
                if _HTML_IMG_RE.search(content):
                    has_images = True
                add_block(BlockType.PARAGRAPH, content, metadata={"html_block": True})
            idx += 1
            continue

        idx += 1

    return blocks, has_images, block_index


class MarkdownParser:
    """``DocumentParserPort`` adapter for Markdown and plain text files."""

    @property
    def supported_extensions(self) -> tuple[str, ...]:
        """Normalized extensions handled by ``MarkdownParser``."""
        return (".md", ".markdown", ".txt")

    def parse(self, source: Path | str, *, is_raw_text: bool = False) -> DocumentIR:
        """Parse a Markdown file path or raw Markdown string into ``DocumentIR``."""
        raw_text, source_label = read_utf8_text(source, is_raw_text=is_raw_text)
        body, frontmatter = _strip_yaml_frontmatter(raw_text)
        doc_key = raw_text if is_raw_text else source_label
        doc_id = make_doc_id("md", doc_key)

        try:
            blocks, has_images, _ = parse_markdown_blocks(body, doc_id=doc_id)
        except Exception as exc:  # pragma: no cover - defensive guard
            raise DocumentParseError(f"Failed to parse Markdown document: {exc}") from exc

        doc_metadata: dict[str, Any] = {"is_raw_text": is_raw_text}
        if frontmatter:
            doc_metadata["frontmatter"] = frontmatter

        return DocumentIR(
            doc_id=doc_id,
            source=source_label,
            format="markdown",
            blocks=tuple(blocks),
            has_images=has_images,
            metadata=doc_metadata,
        )
