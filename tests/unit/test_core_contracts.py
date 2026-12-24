"""Unit tests for Stage 1 Hexagonal Architecture core contracts, config, ports, and registry."""

from __future__ import annotations

import ast
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any, cast

import pytest
from pydantic import ValidationError

from porul_chunker import (
    Block,
    BlockType,
    BoundaryDetectorPort,
    ChunkerConfig,
    ChunkMetadata,
    DocumentIR,
    DocumentParserPort,
    ImageSummarizerPort,
    ParserRegistrationError,
    ParserRegistry,
    PorulChunk,
    TokenizerPort,
    UnsupportedFormatError,
    __version__,
)


class _DummyMarkdownParser:
    supported_extensions: tuple[str, ...] = (".md", "markdown")

    def parse(self, source: Path | str, *, is_raw_text: bool = False) -> DocumentIR:
        return DocumentIR(
            doc_id="doc-1",
            source=str(source),
            format="markdown",
            blocks=(
                Block(
                    block_id="blk-1",
                    block_type=BlockType.HEADING,
                    content="Title",
                    level=1,
                    heading_path=("Title",),
                ),
            ),
            metadata={"is_raw_text": is_raw_text},
        )


class _DummyOverrideParser:
    @property
    def supported_extensions(self) -> tuple[str, ...]:
        return (".MD",)

    def parse(self, source: Path | str, *, is_raw_text: bool = False) -> DocumentIR:
        return DocumentIR(doc_id="override", source=str(source), format="md")


class _DummyEmptyExtensionsParser:
    supported_extensions: tuple[str, ...] = ()

    def parse(self, source: Path | str, *, is_raw_text: bool = False) -> DocumentIR:
        return DocumentIR(doc_id="empty", source=str(source), format="none")


class _DummyBoundaryDetector:
    def predict_boundaries(self, blocks: Sequence[Block]) -> list[float]:
        if not blocks:
            return []
        return [0.0] + [0.75 for _ in blocks[1:]]


class _DummyTokenizer:
    def count_tokens(self, text: str) -> int:
        return len(text.split())

    def split_by_tokens(
        self,
        text: str,
        max_tokens: int,
        overlap_tokens: int = 0,
    ) -> list[str]:
        words = text.split()
        if not words:
            return []
        step = max(1, max_tokens - overlap_tokens)
        return [" ".join(words[i : i + max_tokens]) for i in range(0, len(words), step)]


class _DummyImageSummarizer:
    def summarize(self, image_bytes: bytes, context: str = "") -> str:
        return f"image({len(image_bytes)}B): {context}"


def test_package_version() -> None:
    assert __version__ == "0.1.0"


def test_block_type_enum_members() -> None:
    assert [member.name for member in BlockType] == [
        "HEADING",
        "PARAGRAPH",
        "CODE",
        "TABLE",
        "LIST",
        "IMAGE_PLACEHOLDER",
    ]


def test_domain_models_are_immutable() -> None:
    block = Block(
        block_id="b1",
        block_type=BlockType.PARAGRAPH,
        content="Hello world",
        level=None,
        heading_path=("Intro",),
        page_number=1,
        language=None,
        metadata={"lang": "en"},
    )
    doc = DocumentIR(
        doc_id="d1",
        source="notes.md",
        format="markdown",
        blocks=(block,),
        has_images=False,
        metadata={"author": "tester"},
    )
    chunk_meta = ChunkMetadata(
        source="notes.md",
        page_numbers=(1,),
        heading_path=("Intro",),
        has_table=False,
        has_code=False,
        has_images=False,
        extra={"strategy": "test"},
    )
    chunk = PorulChunk(
        chunk_id="c1",
        embed_text="Intro\n\nHello world",
        raw_content="Hello world",
        chunk_type="paragraph",
        token_count=2,
        metadata=chunk_meta,
    )

    mutations: tuple[tuple[object, str, object], ...] = (
        (block, "content", "mutated"),
        (doc, "source", "other.md"),
        (chunk_meta, "has_table", True),
        (chunk, "token_count", 99),
    )
    for instance, attr, value in mutations:
        with pytest.raises(ValidationError):
            setattr(instance, attr, value)


def test_chunker_config_valid_and_immutable() -> None:
    default_cfg = ChunkerConfig()
    assert default_cfg.min_tokens < default_cfg.max_tokens
    assert 0.0 <= default_cfg.boundary_threshold <= 1.0

    custom_cfg = ChunkerConfig(
        min_tokens=32,
        max_tokens=256,
        target_tokens=128,
        overlap_tokens=16,
        boundary_threshold=0.65,
    )
    assert custom_cfg.target_tokens == 128

    attr_name = "max_tokens"
    with pytest.raises(ValidationError):
        setattr(custom_cfg, attr_name, 1024)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"min_tokens": 100, "max_tokens": 100},
        {"min_tokens": 200, "max_tokens": 100},
        {"min_tokens": 64, "max_tokens": 128, "overlap_tokens": 128},
        {"min_tokens": 64, "max_tokens": 256, "target_tokens": 32},
        {"min_tokens": 64, "max_tokens": 256, "target_tokens": 512},
        {"boundary_threshold": -0.1},
        {"boundary_threshold": 1.1},
        {"min_tokens": 0, "max_tokens": 10},
        {"unknown_option": True},
    ],
)
def test_chunker_config_rejects_invalid_values(kwargs: dict[str, Any]) -> None:
    with pytest.raises(ValidationError):
        ChunkerConfig(**kwargs)


def test_parser_registry_lookup_and_normalization() -> None:
    registry = ParserRegistry()
    parser = _DummyMarkdownParser()
    registry.register(parser)

    assert len(registry) == 2
    assert registry.supported_extensions == (".markdown", ".md")
    assert ".md" in registry
    assert "MD" in registry
    assert Path("docs/readme.Md") in registry

    assert registry.get_parser(".md") is parser
    assert registry.get_parser("md") is parser
    assert registry.get_parser("GUIDE.MARKDOWN") is parser
    assert registry.get_parser(Path("sub/dir/notes.md")) is parser
    assert registry.is_supported("notes.md")
    assert not registry.is_supported(".pdf")

    with pytest.raises(UnsupportedFormatError) as exc_info:
        registry.get_parser(".pdf")
    assert exc_info.value.extension == ".pdf"
    assert exc_info.value.available_extensions == (".markdown", ".md")


def test_parser_registry_conflicts_overwrite_and_unregister() -> None:
    registry = ParserRegistry()
    first = _DummyMarkdownParser()
    second = _DummyOverrideParser()

    registry.register(first)

    with pytest.raises(ParserRegistrationError):
        registry.register(second)

    registry.register(second, overwrite=True)
    assert registry.get_parser(".md") is second
    assert registry.get_parser(".markdown") is first

    removed = registry.unregister("md")
    assert removed is second
    assert not registry.is_supported(".md")

    registry.clear()
    assert len(registry) == 0


def test_parser_registry_rejects_invalid_adapters() -> None:
    registry = ParserRegistry()

    with pytest.raises(ParserRegistrationError):
        registry.register(cast(DocumentParserPort, object()))

    with pytest.raises(ParserRegistrationError):
        registry.register(_DummyEmptyExtensionsParser())


def test_runtime_checkable_protocols() -> None:
    parser = _DummyMarkdownParser()
    detector = _DummyBoundaryDetector()
    tokenizer = _DummyTokenizer()
    summarizer = _DummyImageSummarizer()

    assert isinstance(parser, DocumentParserPort)
    assert isinstance(detector, BoundaryDetectorPort)
    assert isinstance(tokenizer, TokenizerPort)
    assert isinstance(summarizer, ImageSummarizerPort)

    assert not isinstance(object(), DocumentParserPort)
    assert not isinstance(object(), BoundaryDetectorPort)
    assert not isinstance(object(), TokenizerPort)
    assert not isinstance(object(), ImageSummarizerPort)

    blocks = (
        Block(block_id="1", block_type=BlockType.HEADING, content="H1", level=1),
        Block(block_id="2", block_type=BlockType.PARAGRAPH, content="Body"),
    )
    probs = detector.predict_boundaries(blocks)
    assert probs[0] == 0.0
    assert len(probs) == len(blocks)


def test_core_has_strict_dependency_inversion() -> None:
    """Ensure core/ imports only stdlib, pydantic, and porul_chunker.core."""
    core_dir = Path(__file__).resolve().parents[2] / "src" / "porul_chunker" / "core"
    allowed_roots = set(sys.stdlib_module_names) | {"pydantic", "porul_chunker"}

    for py_file in core_dir.glob("*.py"):
        source = py_file.read_text(encoding="utf-8")
        tree = ast.parse(source, filename=str(py_file))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    root = alias.name.split(".")[0]
                    assert root in allowed_roots, f"Disallowed import {alias.name} in {py_file}"
            elif isinstance(node, ast.ImportFrom) and node.module is not None:
                root = node.module.split(".")[0]
                assert root in allowed_roots, f"Disallowed import {node.module} in {py_file}"
