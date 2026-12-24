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
_FENCE_OPEN_RE = re.compile(r"^\s*(`{3,}|~{3,})")
_LEADING_HASH_RE = re.compile(r"^#{1,6}\s+")
_HEADING_ANCHOR_RE = re.compile(r"\s*\{\s*#[A-Za-z0-9_.:-]+(?:\s+\.[A-Za-z0-9_-]+)*\s*\}")
_MKDOCS_INCLUDE_RE = re.compile(r"\{\*.*?\*\}", re.DOTALL)
_DOCFX_CODE_RE = re.compile(r":::code\b.*?:::", re.DOTALL)
_DOCFX_INCLUDE_RE = re.compile(r"\[!INCLUDE\s*(?:\[[^\]]*\]\([^)]*\)|[^\]]*)\]", re.IGNORECASE)
_DOCFX_ZONE_LINE_RE = re.compile(r"^\s*:::zone(?:-end)?\b[^\n]*$", re.IGNORECASE)
_BR_TAG_RE = re.compile(r"^<br\s*/?>$", re.IGNORECASE)
_BOUNDARY_HTML_TAG_RE = re.compile(r"^</?(?:code|a)\b[^>]*>$", re.IGNORECASE)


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


def strip_docs_directives(markdown_text: str) -> str:
    """Remove MkDocs/DocFX directives outside fenced or indented code blocks."""
    lines = markdown_text.split("\n")
    segments: list[tuple[bool, list[str]]] = []
    current_lines: list[str] = []
    in_fence = False
    fence_char = ""
    fence_len = 0

    for line in lines:
        if not in_fence:
            fence_match = _FENCE_OPEN_RE.match(line)
            if fence_match and not line.startswith(("    ", "\t")):
                if current_lines:
                    segments.append((False, current_lines))
                    current_lines = []
                marker = fence_match.group(1)
                in_fence = True
                fence_char = marker[0]
                fence_len = len(marker)
                current_lines.append(line)
                continue
            current_lines.append(line)
        else:
            current_lines.append(line)
            stripped = line.strip()
            if (
                len(stripped) >= fence_len
                and set(stripped) == {fence_char}
            ):
                segments.append((True, current_lines))
                current_lines = []
                in_fence = False
                fence_char = ""
                fence_len = 0

    if current_lines:
        segments.append((in_fence, current_lines))

    cleaned_segments: list[str] = []
    for is_code_fence, seg_lines in segments:
        if is_code_fence:
            cleaned_segments.append("\n".join(seg_lines))
            continue

        filtered_lines: list[str] = []
        for seg_line in seg_lines:
            if not seg_line.startswith(("    ", "\t")) and _DOCFX_ZONE_LINE_RE.match(seg_line):
                continue
            filtered_lines.append(seg_line)

        text = "\n".join(filtered_lines)
        text = _MKDOCS_INCLUDE_RE.sub("", text)
        text = _DOCFX_CODE_RE.sub("", text)
        text = _DOCFX_INCLUDE_RE.sub("", text)
        cleaned_segments.append(text)

    return "\n".join(cleaned_segments)


def clean_heading_text(text: str) -> str:
    """Strip leading ATX ``#`` markers and MkDocs heading anchor attributes."""
    cleaned = _LEADING_HASH_RE.sub("", text.strip())
    cleaned = _HEADING_ANCHOR_RE.sub("", cleaned)
    return " ".join(cleaned.split())


def _needs_boundary_space(prev_char: str, next_char: str) -> bool:
    """Return True when joining two inline tokens without a space would smash words."""
    if prev_char.isspace() or next_char.isspace():
        return False
    prev_word = prev_char.isalnum() or prev_char in {"_", ")", "]"}
    next_word = next_char.isalnum() or next_char in {"_", "/", "(", "["}
    return prev_word and next_word


def extract_inline_text(token: Token) -> str:
    """Extract clean readable text from an inline token without smashing adjacent words."""
    if not token.children:
        raw = _MKDOCS_INCLUDE_RE.sub("", token.content)
        raw = _DOCFX_CODE_RE.sub("", raw)
        raw = _DOCFX_INCLUDE_RE.sub("", raw)
        return " ".join(raw.split())

    parts: list[str] = []
    boundary_crossed = False

    for child in token.children:
        if child.type in {"link_open", "link_close"}:
            boundary_crossed = True
            continue

        if child.type in {"softbreak", "hardbreak"}:
            parts.append(" ")
            boundary_crossed = False
            continue

        if child.type == "html_inline":
            if _BR_TAG_RE.match(child.content.strip()):
                parts.append(" ")
                boundary_crossed = False
            elif _BOUNDARY_HTML_TAG_RE.match(child.content.strip()):
                boundary_crossed = True
            continue

        is_delimited = child.type in {"code_inline", "image"}
        if child.type in {"text", "code_inline", "image"}:
            piece = child.content
            if not piece:
                if is_delimited:
                    boundary_crossed = True
                continue

            if (boundary_crossed or is_delimited) and parts:
                prev_tail = parts[-1][-1]
                if _needs_boundary_space(prev_tail, piece[0]):
                    parts.append(" ")

            parts.append(piece)
            boundary_crossed = is_delimited

    text = " ".join("".join(parts).split())
    text = _MKDOCS_INCLUDE_RE.sub("", text)
    text = _DOCFX_CODE_RE.sub("", text)
    text = _DOCFX_INCLUDE_RE.sub("", text)
    return " ".join(text.split())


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
    cleaned_markdown = strip_docs_directives(markdown_text)
    tracker = heading_tracker if heading_tracker is not None else HeadingTracker()
    md = MarkdownIt("commonmark").enable("table")
    tokens = md.parse(cleaned_markdown)
    lines = cleaned_markdown.split("\n")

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
                heading_text = clean_heading_text(extract_inline_text(tokens[idx + 1]))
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
