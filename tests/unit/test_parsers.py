"""Unit tests for document parser adapters and default parser registration."""

from __future__ import annotations

import sys
from html.parser import HTMLParser as StdlibHTMLParser
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import Any

import pytest

from porul_chunker.adapters.parsers import (
    DocxParser,
    HtmlParser,
    MarkdownParser,
    MissingDependencyError,
    PdfParser,
    register_default_parsers,
)
from porul_chunker.core.exceptions import DocumentParseError, ParserRegistrationError
from porul_chunker.core.models import BlockType, DocumentIR
from porul_chunker.core.ports import DocumentParserPort
from porul_chunker.core.registry import ParserRegistry

FIXTURES_DIR = Path(__file__).resolve().parents[1] / "fixtures"


# ---------------------------------------------------------------------------
# Lightweight stdlib-backed fake BeautifulSoup for testing HtmlParser
# when optional [html] extras are not installed in the environment.
# ---------------------------------------------------------------------------


class _FakeNavigableText(str):
    name: None = None


class _FakeTag:
    def __init__(self, name: str, attrs: dict[str, Any] | None = None) -> None:
        self.name: str = name
        self.attrs: dict[str, Any] = attrs or {}
        self.children: list[_FakeTag | _FakeNavigableText] = []
        self.parent: _FakeTag | None = None

    def append(self, child: _FakeTag | _FakeNavigableText) -> None:
        if isinstance(child, _FakeTag):
            child.parent = self
        self.children.append(child)

    def decompose(self) -> None:
        if self.parent is not None and self in self.parent.children:
            self.parent.children.remove(self)
            self.parent = None

    def get(self, key: str, default: Any = None) -> Any:
        return self.attrs.get(key, default)

    def find_parent(self, name: str) -> _FakeTag | None:
        cur = self.parent
        while cur is not None:
            if cur.name == name:
                return cur
            cur = cur.parent
        return None

    def find(self, name: str) -> _FakeTag | None:
        for child in self.children:
            if isinstance(child, _FakeTag):
                if child.name == name:
                    return child
                nested = child.find(name)
                if nested is not None:
                    return nested
        return None

    def find_all(
        self,
        names: str | list[str] | set[str] | frozenset[str] | None = None,
        *,
        attrs: dict[str, Any] | None = None,
        recursive: bool = True,
    ) -> list[_FakeTag]:
        target_names: set[str] | None = None
        if isinstance(names, str):
            target_names = {names}
        elif names is not None:
            target_names = set(names)

        matches: list[_FakeTag] = []
        for child in self.children:
            if not isinstance(child, _FakeTag):
                continue
            name_ok = target_names is None or child.name in target_names
            attrs_ok = True
            if attrs:
                for k, v in attrs.items():
                    if v is True:
                        attrs_ok = attrs_ok and (k in child.attrs)
                    else:
                        attrs_ok = attrs_ok and (child.attrs.get(k) == v)
            if name_ok and attrs_ok:
                matches.append(child)
            if recursive:
                matches.extend(child.find_all(names, attrs=attrs, recursive=True))
        return matches

    def get_text(self, separator: str = "", strip: bool = False) -> str:
        parts: list[str] = []
        for child in self.children:
            if isinstance(child, _FakeTag):
                val = child.get_text(separator=separator, strip=strip)
            else:
                val = str(child).strip() if strip else str(child)
            if val:
                parts.append(val)
        return separator.join(parts)


class _DOMBuilder(StdlibHTMLParser):
    _VOID_TAGS = frozenset({"img", "meta", "link", "br", "hr", "input"})

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.root = _FakeTag("[document]")
        self._stack: list[_FakeTag] = [self.root]

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        parsed_attrs: dict[str, Any] = {}
        for k, v in attrs:
            if k == "class" and v is not None:
                parsed_attrs[k] = v.split()
            else:
                parsed_attrs[k] = v or ""
        node = _FakeTag(tag.lower(), parsed_attrs)
        self._stack[-1].append(node)
        if tag.lower() not in self._VOID_TAGS:
            self._stack.append(node)

    def handle_startendtag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        parsed_attrs: dict[str, Any] = {k: (v or "") for k, v in attrs}
        self._stack[-1].append(_FakeTag(tag.lower(), parsed_attrs))

    def handle_endtag(self, tag: str) -> None:
        target = tag.lower()
        for idx in range(len(self._stack) - 1, 0, -1):
            if self._stack[idx].name == target:
                del self._stack[idx:]
                break

    def handle_data(self, data: str) -> None:
        self._stack[-1].append(_FakeNavigableText(data))


class _FakeBeautifulSoup(_FakeTag):
    def __init__(self, markup: str, parser: str = "html.parser") -> None:
        super().__init__("[document]")
        _ = parser
        builder = _DOMBuilder()
        builder.feed(markup)
        builder.close()
        self.children = builder.root.children
        for child in self.children:
            if isinstance(child, _FakeTag):
                child.parent = self

    @property
    def body(self) -> _FakeTag | None:
        return self.find("body")

    @property
    def title(self) -> _FakeTag | None:
        return self.find("title")


def _install_fake_bs4(monkeypatch: pytest.MonkeyPatch) -> None:
    fake_bs4 = ModuleType("bs4")
    fake_bs4.BeautifulSoup = _FakeBeautifulSoup  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "bs4", fake_bs4)


# ---------------------------------------------------------------------------
# Protocol & Registry tests
# ---------------------------------------------------------------------------


def test_all_parsers_satisfy_port_and_register_defaults() -> None:
    parsers: tuple[object, ...] = (
        MarkdownParser(),
        HtmlParser(),
        DocxParser(),
        PdfParser(),
    )
    for parser in parsers:
        assert isinstance(parser, DocumentParserPort)

    registry = ParserRegistry()
    register_default_parsers(registry)

    assert registry.supported_extensions == (
        ".docx",
        ".htm",
        ".html",
        ".markdown",
        ".md",
        ".pdf",
        ".txt",
    )
    assert isinstance(registry.get_parser("guide.md"), MarkdownParser)
    assert isinstance(registry.get_parser("notes.txt"), MarkdownParser)
    assert isinstance(registry.get_parser("page.html"), HtmlParser)
    assert isinstance(registry.get_parser("page.htm"), HtmlParser)
    assert isinstance(registry.get_parser("report.docx"), DocxParser)
    assert isinstance(registry.get_parser("paper.pdf"), PdfParser)

    with pytest.raises(ParserRegistrationError):
        register_default_parsers(registry)

    register_default_parsers(registry, overwrite=True)
    assert len(registry) == 7


# ---------------------------------------------------------------------------
# MarkdownParser tests
# ---------------------------------------------------------------------------


def test_markdown_parser_parses_fixture_with_frontmatter_headings_code_table() -> None:
    fixture_path = FIXTURES_DIR / "sample.md"
    parser = MarkdownParser()
    doc = parser.parse(fixture_path)

    assert isinstance(doc, DocumentIR)
    assert doc.format == "markdown"
    assert doc.source == str(fixture_path)
    assert doc.has_images is True
    assert "frontmatter" in doc.metadata
    assert "PorulChunker Architecture Guide" in str(doc.metadata["frontmatter"])

    # Ensure YAML frontmatter keys were stripped and not emitted as blocks.
    assert all("author: Core Team" not in block.content for block in doc.blocks)

    headings = [b for b in doc.blocks if b.block_type == BlockType.HEADING]
    assert [(b.level, b.content, b.heading_path) for b in headings] == [
        (1, "Architecture Overview", ("Architecture Overview",)),
        (2, "Parser Layer", ("Architecture Overview", "Parser Layer")),
        (
            3,
            "Markdown Support",
            ("Architecture Overview", "Parser Layer", "Markdown Support"),
        ),
        (
            3,
            "Supported Formats",
            ("Architecture Overview", "Parser Layer", "Supported Formats"),
        ),
        (2, "Pipeline Layer", ("Architecture Overview", "Pipeline Layer")),
        (1, "Conclusion", ("Conclusion",)),
    ]

    code_blocks = [b for b in doc.blocks if b.block_type == BlockType.CODE]
    assert len(code_blocks) == 2
    assert code_blocks[0].language == "python"
    assert code_blocks[0].content.startswith("```python")
    assert "parser = MarkdownParser()" in code_blocks[0].content
    assert code_blocks[0].heading_path == (
        "Architecture Overview",
        "Parser Layer",
        "Markdown Support",
    )
    assert code_blocks[1].language == "bash"
    assert code_blocks[1].content.startswith("~~~bash")

    table_blocks = [b for b in doc.blocks if b.block_type == BlockType.TABLE]
    assert len(table_blocks) == 1
    assert "| Format | Extension | Extra |" in table_blocks[0].content
    assert "| PDF | .pdf | pdf |" in table_blocks[0].content
    assert table_blocks[0].heading_path == (
        "Architecture Overview",
        "Parser Layer",
        "Supported Formats",
    )

    list_blocks = [b for b in doc.blocks if b.block_type == BlockType.LIST]
    assert len(list_blocks) == 2

    img_blocks = [b for b in doc.blocks if b.block_type == BlockType.IMAGE_PLACEHOLDER]
    assert len(img_blocks) == 1
    assert img_blocks[0].metadata["src"] == "diagrams/architecture.png"
    assert img_blocks[0].metadata["alt"] == "Architecture Diagram"


def test_markdown_parser_raw_text_and_edge_cases(tmp_path: Path) -> None:
    parser = MarkdownParser()
    raw = "# Intro\n\nHello **world**.\n\n## Details\n\n```json\n{\"ok\": true}\n```\n"
    doc = parser.parse(raw, is_raw_text=True)

    assert doc.source == "<raw_text>"
    assert doc.metadata["is_raw_text"] is True
    assert doc.has_images is False
    assert len(doc.blocks) == 4
    assert doc.blocks[1].heading_path == ("Intro",)
    assert doc.blocks[3].block_type == BlockType.CODE
    assert doc.blocks[3].language == "json"
    assert doc.blocks[3].heading_path == ("Intro", "Details")

    # Missing file and invalid raw-text type raise DocumentParseError.
    with pytest.raises(DocumentParseError):
        parser.parse(tmp_path / "missing.md")

    with pytest.raises(DocumentParseError):
        parser.parse(tmp_path / "sample.md", is_raw_text=True)

    # Empty markdown and thematic break without closing frontmatter delimiter.
    empty_doc = parser.parse("   \n\n", is_raw_text=True)
    assert empty_doc.blocks == ()
    assert empty_doc.has_images is False

    hr_doc = parser.parse("---\n\n# After Break\n\nBody text.", is_raw_text=True)
    assert "frontmatter" not in hr_doc.metadata
    assert [b.content for b in hr_doc.blocks] == ["After Break", "Body text."]


def test_markdown_parser_strips_heading_anchors_directives_and_keeps_spacing() -> None:
    parser = MarkdownParser()
    raw = (
        "# Pydantic`bytes`and[Files](files.md) { #pydantic-bytes }\n\n"
        "{* ../../docs_src/example.py *}\n\n"
        "Body paragraph.\n\n"
        ":::code language=\"csharp\" source=\"./A.cs\" id=\"S1\":::\n\n"
        "[!INCLUDE [Note](~/note.md)]\n\n"
        ":::zone target=\"docs\"\n"
        "Inside zone.\n"
        ":::zone-end\n"
    )
    doc = parser.parse(raw, is_raw_text=True)
    assert [(b.block_type, b.content, b.heading_path) for b in doc.blocks] == [
        (BlockType.HEADING, "Pydantic bytes and Files", ("Pydantic bytes and Files",)),
        (BlockType.PARAGRAPH, "Body paragraph.", ("Pydantic bytes and Files",)),
        (BlockType.PARAGRAPH, "Inside zone.", ("Pydantic bytes and Files",)),
    ]


# ---------------------------------------------------------------------------
# HtmlParser tests
# ---------------------------------------------------------------------------


def test_html_parser_raises_typed_error_when_missing_dependency(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setitem(sys.modules, "bs4", None)
    parser = HtmlParser()
    with pytest.raises(MissingDependencyError) as exc_info:
        parser.parse("<h1>Hello</h1>", is_raw_text=True)
    assert isinstance(exc_info.value, DocumentParseError)
    assert exc_info.value.extra == "html"


def test_html_parser_parses_fixture_strips_boilerplate_and_converts_tables(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _install_fake_bs4(monkeypatch)
    fixture_path = FIXTURES_DIR / "sample.html"
    parser = HtmlParser()
    doc = parser.parse(fixture_path)

    assert doc.format == "html"
    assert doc.source == str(fixture_path)
    assert doc.has_images is True
    assert doc.metadata["title"] == "PorulChunker HTML Fixture"

    all_text = "\n".join(block.content for block in doc.blocks)
    assert "analytics script" not in all_text
    assert "Home" not in all_text
    assert "Promotional sidebar" not in all_text
    assert "Copyright 2026" not in all_text

    headings = [b for b in doc.blocks if b.block_type == BlockType.HEADING]
    assert [(b.level, b.content, b.heading_path) for b in headings] == [
        (1, "User Guide", ("User Guide",)),
        (2, "Quick Start", ("User Guide", "Quick Start")),
        (3, "Configuration Options", ("User Guide", "Quick Start", "Configuration Options")),
    ]

    code_blocks = [b for b in doc.blocks if b.block_type == BlockType.CODE]
    assert len(code_blocks) == 1
    assert code_blocks[0].language == "python"
    assert "def chunk_doc" in code_blocks[0].content
    assert code_blocks[0].heading_path == ("User Guide", "Quick Start")

    table_blocks = [b for b in doc.blocks if b.block_type == BlockType.TABLE]
    assert len(table_blocks) == 1
    assert table_blocks[0].content == (
        "| Option | Default | Description |\n"
        "| --- | --- | --- |\n"
        "| min_tokens | 64 | Minimum chunk token target |\n"
        "| max_tokens | 512 | Hard upper token limit |"
    )
    assert table_blocks[0].heading_path == (
        "User Guide",
        "Quick Start",
        "Configuration Options",
    )

    list_blocks = [b for b in doc.blocks if b.block_type == BlockType.LIST]
    assert len(list_blocks) == 1
    assert "- Strips navigation and footer boilerplate" in list_blocks[0].content

    img_blocks = [b for b in doc.blocks if b.block_type == BlockType.IMAGE_PLACEHOLDER]
    assert len(img_blocks) == 1
    assert img_blocks[0].metadata == {"alt": "Chunking Flow", "src": "assets/flow.png"}


def test_html_parser_with_trafilatura_flag(monkeypatch: pytest.MonkeyPatch) -> None:
    _install_fake_bs4(monkeypatch)
    fake_trafilatura = ModuleType("trafilatura")

    def _fake_extract(html: str, **_kwargs: Any) -> str:
        _ = html
        return "<html><body><h1>Main</h1><p>Cleaned body</p></body></html>"

    fake_trafilatura.extract = _fake_extract  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "trafilatura", fake_trafilatura)

    doc = HtmlParser(use_trafilatura=True).parse("<nav>x</nav><p>raw</p>", is_raw_text=True)
    assert [b.content for b in doc.blocks] == ["Main", "Cleaned body"]


# ---------------------------------------------------------------------------
# DocxParser tests
# ---------------------------------------------------------------------------


def test_docx_parser_raises_typed_error_when_missing_dependency(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    monkeypatch.setitem(sys.modules, "docx", None)
    dummy = tmp_path / "sample.docx"
    dummy.write_bytes(b"placeholder")

    parser = DocxParser()
    with pytest.raises(MissingDependencyError) as exc_info:
        parser.parse(dummy)
    assert isinstance(exc_info.value, DocumentParseError)
    assert exc_info.value.extra == "docx"

    with pytest.raises(DocumentParseError):
        parser.parse("raw docx", is_raw_text=True)


def test_docx_parser_parses_headings_paragraphs_lists_images_and_tables(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    p1_elem = SimpleNamespace(xml="<w:p/>")
    p2_elem = SimpleNamespace(xml="<w:p/>")
    p3_elem = SimpleNamespace(xml="<w:p/>")
    p4_elem = SimpleNamespace(xml="<w:p><w:drawing><a:blip/></w:drawing></w:p>")
    t1_elem = SimpleNamespace(xml="<w:tbl/>")

    def make_para(text: str, style_name: str, elem: Any) -> Any:
        return SimpleNamespace(
            text=text,
            style=SimpleNamespace(name=style_name),
            _element=elem,
        )

    def make_table(rows: list[list[str]], elem: Any) -> Any:
        row_objs = [
            SimpleNamespace(cells=[SimpleNamespace(text=cell) for cell in row]) for row in rows
        ]
        return SimpleNamespace(rows=row_objs, _element=elem)

    fake_doc = SimpleNamespace(
        paragraphs=[
            make_para("Project Spec", "Title", p1_elem),
            make_para("Overview paragraph.", "Normal", p2_elem),
            make_para("Data Model", "Heading 2", p3_elem),
            make_para("First bullet", "List Bullet", SimpleNamespace(xml="<w:p/>")),
            make_para("Second bullet", "List Bullet", SimpleNamespace(xml="<w:p/>")),
            make_para("Diagram caption", "Normal", p4_elem),
        ],
        tables=[
            make_table([["Field", "Type"], ["doc_id", "str"], ["blocks", "tuple"]], t1_elem),
        ],
        element=SimpleNamespace(
            body=[
                p1_elem,
                p2_elem,
                p3_elem,
                t1_elem,
                p4_elem,
            ]
        ),
    )
    # Append list paragraphs into body order after table and before p4_elem.
    list_p1_elem = fake_doc.paragraphs[3]._element
    list_p2_elem = fake_doc.paragraphs[4]._element
    fake_doc.element.body = [
        p1_elem,
        p2_elem,
        p3_elem,
        t1_elem,
        list_p1_elem,
        list_p2_elem,
        p4_elem,
    ]

    fake_docx = ModuleType("docx")
    fake_docx.Document = lambda _path: fake_doc  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "docx", fake_docx)

    docx_path = tmp_path / "spec.docx"
    docx_path.write_bytes(b"PK\x03\x04")

    doc = DocxParser().parse(docx_path)
    assert doc.format == "docx"
    assert doc.has_images is True

    # Interleaved body order: Title -> Para -> H2 -> Table -> List -> Para -> ImagePlaceholder
    assert [b.block_type for b in doc.blocks] == [
        BlockType.HEADING,
        BlockType.PARAGRAPH,
        BlockType.HEADING,
        BlockType.TABLE,
        BlockType.LIST,
        BlockType.PARAGRAPH,
        BlockType.IMAGE_PLACEHOLDER,
    ]
    assert doc.blocks[0].level == 1
    assert doc.blocks[2].heading_path == ("Project Spec", "Data Model")
    assert doc.blocks[3].heading_path == ("Project Spec", "Data Model")
    assert doc.blocks[3].content == (
        "| Field | Type |\n"
        "| --- | --- |\n"
        "| doc_id | str |\n"
        "| blocks | tuple |"
    )
    assert doc.blocks[4].content == "- First bullet\n- Second bullet"
    assert doc.blocks[6].heading_path == ("Project Spec", "Data Model")


# ---------------------------------------------------------------------------
# PdfParser tests
# ---------------------------------------------------------------------------


def test_pdf_parser_raises_typed_error_when_missing_dependency(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    monkeypatch.setitem(sys.modules, "pymupdf4llm", None)
    dummy = tmp_path / "sample.pdf"
    dummy.write_bytes(b"%PDF-1.4")

    parser = PdfParser()
    with pytest.raises(MissingDependencyError) as exc_info:
        parser.parse(dummy)
    assert isinstance(exc_info.value, DocumentParseError)
    assert exc_info.value.extra == "pdf"

    with pytest.raises(DocumentParseError):
        parser.parse("raw pdf", is_raw_text=True)


def test_pdf_parser_preserves_page_numbers_tables_headings_and_image_placeholders(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    pages = [
        {
            "metadata": {"page": 1},
            "text": "# Annual Report\n\nExecutive summary paragraph.\n",
            "images": [],
        },
        {
            "metadata": {"page": 2},
            "text": (
                "## Metrics\n\n"
                "| Metric | Value |\n"
                "| --- | --- |\n"
                "| Latency | 12ms |\n"
            ),
            "images": [{"number": 0, "xref": 42, "width": 640, "height": 480, "ext": "png"}],
        },
    ]

    fake_pymupdf4llm = ModuleType("pymupdf4llm")
    fake_pymupdf4llm.to_markdown = lambda _path, page_chunks=True: pages  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "pymupdf4llm", fake_pymupdf4llm)

    pdf_path = tmp_path / "report.pdf"
    pdf_path.write_bytes(b"%PDF-1.4")

    doc = PdfParser().parse(pdf_path)
    assert doc.format == "pdf"
    assert doc.has_images is True
    assert doc.metadata["page_count"] == 2

    assert [b.page_number for b in doc.blocks] == [1, 1, 2, 2, 2]
    assert doc.blocks[0].block_type == BlockType.HEADING
    assert doc.blocks[0].heading_path == ("Annual Report",)
    assert doc.blocks[2].block_type == BlockType.HEADING
    assert doc.blocks[2].heading_path == ("Annual Report", "Metrics")
    assert doc.blocks[3].block_type == BlockType.TABLE
    assert "| Latency | 12ms |" in doc.blocks[3].content
    assert doc.blocks[4].block_type == BlockType.IMAGE_PLACEHOLDER
    assert doc.blocks[4].page_number == 2
    assert doc.blocks[4].heading_path == ("Annual Report", "Metrics")
    assert doc.blocks[4].metadata["xref"] == 42

    # Also verify string fallback and image-only page resilience.
    fake_pymupdf4llm.to_markdown = (  # type: ignore[attr-defined]
        lambda _path, page_chunks=True: "# Single\n\nBody."
    )
    str_doc = PdfParser().parse(pdf_path)
    assert str_doc.metadata["page_count"] == 1
    assert [b.page_number for b in str_doc.blocks] == [1, 1]
