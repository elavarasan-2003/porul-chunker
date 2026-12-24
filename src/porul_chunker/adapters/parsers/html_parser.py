"""HTML document parser adapter with lazy-loaded ``bs4`` / ``trafilatura``."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from porul_chunker.adapters.parsers._base import (
    HeadingTracker,
    format_fenced_code,
    format_markdown_table,
    import_optional_module,
    make_block_id,
    make_doc_id,
    read_utf8_text,
)
from porul_chunker.core.exceptions import DocumentParseError
from porul_chunker.core.models import Block, BlockType, DocumentIR

_STRIP_TAGS = frozenset({"script", "style", "noscript", "nav", "footer", "aside", "template"})
_STRIP_ROLES = frozenset({"navigation", "contentinfo"})
_HEADING_TAGS = frozenset({"h1", "h2", "h3", "h4", "h5", "h6"})
_CONTAINER_TAGS = frozenset(
    {"html", "body", "main", "article", "section", "div", "header", "figure", "figcaption"}
)


def _extract_code_language(node: Any) -> str | None:
    """Extract programming language hint from ``class`` attributes on ``<pre>``/``<code>``."""
    candidates: list[Any] = [node]
    code_child = node.find("code") if getattr(node, "name", None) == "pre" else None
    if code_child is not None:
        candidates.insert(0, code_child)

    for elem in candidates:
        classes = elem.get("class") if hasattr(elem, "get") else None
        if isinstance(classes, str):
            classes = classes.split()
        if not classes:
            continue
        for cls in classes:
            cls_str = str(cls).strip()
            if cls_str.startswith("language-"):
                return cls_str.removeprefix("language-") or None
            if cls_str.startswith("lang-"):
                return cls_str.removeprefix("lang-") or None
    return None


def _extract_table_rows(table_node: Any) -> list[list[str]]:
    """Collect cell text rows from an HTML ``<table>``, ignoring nested tables."""
    rows: list[list[str]] = []
    for tr in table_node.find_all("tr"):
        parent_table = tr.find_parent("table")
        if parent_table is not None and parent_table is not table_node:
            continue
        cells = tr.find_all(["th", "td"], recursive=False)
        if not cells:
            cells = tr.find_all(["th", "td"])
        row_text = [" ".join(cell.get_text(" ", strip=True).split()) for cell in cells]
        if any(row_text):
            rows.append(row_text)
    return rows


def _extract_list_markdown(list_node: Any, *, ordered: bool, indent: int = 0) -> str:
    """Convert an HTML ``<ul>`` or ``<ol>`` into Markdown list text."""
    lines: list[str] = []
    prefix_space = "  " * indent
    counter = 1
    for li in list_node.find_all("li", recursive=False):
        item_parts: list[str] = []
        nested_lines: list[str] = []
        for child in li.children:
            child_name = getattr(child, "name", None)
            if child_name in {"ul", "ol"}:
                nested = _extract_list_markdown(
                    child,
                    ordered=(child_name == "ol"),
                    indent=indent + 1,
                )
                if nested:
                    nested_lines.append(nested)
            elif child_name is None:
                text = " ".join(str(child).split())
                if text:
                    item_parts.append(text)
            else:
                text = " ".join(child.get_text(" ", strip=True).split())
                if text:
                    item_parts.append(text)
        bullet = f"{counter}." if ordered else "-"
        item_text = " ".join(item_parts).strip()
        if item_text:
            lines.append(f"{prefix_space}{bullet} {item_text}")
            counter += 1
        lines.extend(nested_lines)
    return "\n".join(lines)


class HtmlParser:
    """``DocumentParserPort`` adapter for HTML documents (requires ``[html]`` extras)."""

    def __init__(self, *, use_trafilatura: bool = False) -> None:
        self._use_trafilatura = use_trafilatura

    @property
    def supported_extensions(self) -> tuple[str, ...]:
        """Normalized extensions handled by ``HtmlParser``."""
        return (".html", ".htm")

    def parse(self, source: Path | str, *, is_raw_text: bool = False) -> DocumentIR:
        """Parse an HTML file or raw HTML string into an immutable ``DocumentIR``."""
        bs4_mod = import_optional_module(
            "bs4",
            package="beautifulsoup4",
            extra="html",
            parser_name="HtmlParser",
        )
        trafilatura_mod: Any | None = None
        if self._use_trafilatura:
            trafilatura_mod = import_optional_module(
                "trafilatura",
                package="trafilatura",
                extra="html",
                parser_name="HtmlParser",
            )

        raw_html, source_label = read_utf8_text(source, is_raw_text=is_raw_text)
        doc_key = raw_html if is_raw_text else source_label
        doc_id = make_doc_id("html", doc_key)

        html_to_parse = raw_html
        if trafilatura_mod is not None:
            extracted = trafilatura_mod.extract(
                raw_html,
                output_format="html",
                include_tables=True,
                include_images=True,
                include_comments=False,
            )
            if isinstance(extracted, str) and extracted.strip():
                html_to_parse = extracted

        try:
            soup_cls = bs4_mod.BeautifulSoup
            soup = soup_cls(html_to_parse, "html.parser")
        except Exception as exc:
            raise DocumentParseError(f"Failed to parse HTML document: {exc}") from exc

        for tag in list(soup.find_all(_STRIP_TAGS)):
            tag.decompose()
        for tag in list(soup.find_all(attrs={"role": True})):
            role = str(tag.get("role", "")).lower()
            if role in _STRIP_ROLES and getattr(tag, "name", None) not in {"body", "html"}:
                tag.decompose()

        tracker = HeadingTracker()
        blocks: list[Block] = []
        has_images = False

        def add_block(
            block_type: BlockType,
            content: str,
            *,
            level: int | None = None,
            language: str | None = None,
            metadata: dict[str, Any] | None = None,
        ) -> None:
            blocks.append(
                Block(
                    block_id=make_block_id(doc_id, len(blocks)),
                    block_type=block_type,
                    content=content,
                    level=level,
                    heading_path=tracker.current_path,
                    language=language,
                    metadata=metadata or {},
                )
            )

        def emit_image(img_node: Any) -> None:
            nonlocal has_images
            has_images = True
            alt = str(img_node.get("alt") or "").strip()
            src = str(img_node.get("src") or "").strip()
            label = alt or src or "image"
            add_block(
                BlockType.IMAGE_PLACEHOLDER,
                f"[Image: {label}]",
                metadata={"alt": alt, "src": src},
            )

        def walk(node: Any) -> None:
            nonlocal has_images
            name = getattr(node, "name", None)
            if name is None:
                text = " ".join(str(node).split())
                if text:
                    add_block(BlockType.PARAGRAPH, text)
                return

            tag_name = str(name).lower()
            if tag_name in _HEADING_TAGS:
                level = int(tag_name[1:])
                text = " ".join(node.get_text(" ", strip=True).split())
                if text:
                    tracker.update(level, text)
                    add_block(BlockType.HEADING, text, level=level)
                return

            if tag_name == "pre":
                code_el = node.find("code")
                raw_code = code_el.get_text() if code_el is not None else node.get_text()
                if raw_code.strip():
                    language = _extract_code_language(node)
                    add_block(
                        BlockType.CODE,
                        format_fenced_code(raw_code, language=language),
                        language=language,
                    )
                return

            if tag_name == "table":
                rows = _extract_table_rows(node)
                md_table = format_markdown_table(rows)
                if md_table:
                    add_block(BlockType.TABLE, md_table)
                return

            if tag_name in {"ul", "ol"}:
                list_md = _extract_list_markdown(node, ordered=(tag_name == "ol"))
                if list_md:
                    add_block(BlockType.LIST, list_md)
                return

            if tag_name == "img":
                emit_image(node)
                return

            if tag_name in {"p", "blockquote"}:
                imgs = list(node.find_all("img"))
                text = " ".join(node.get_text(" ", strip=True).split())
                if imgs:
                    has_images = True
                if not text and imgs:
                    for img in imgs:
                        emit_image(img)
                    return
                if text:
                    meta = {"blockquote": True} if tag_name == "blockquote" else None
                    add_block(BlockType.PARAGRAPH, text, metadata=meta)
                return

            if tag_name in _CONTAINER_TAGS:
                for child in node.children:
                    walk(child)
                return

            for child in node.children:
                walk(child)

        root = soup.body if soup.body is not None else soup
        for child in root.children:
            walk(child)

        title_text = ""
        if soup.title is not None:
            title_text = " ".join(soup.title.get_text(" ", strip=True).split())
        doc_metadata: dict[str, Any] = {"is_raw_text": is_raw_text}
        if title_text:
            doc_metadata["title"] = title_text

        return DocumentIR(
            doc_id=doc_id,
            source=source_label,
            format="html",
            blocks=tuple(blocks),
            has_images=has_images,
            metadata=doc_metadata,
        )
