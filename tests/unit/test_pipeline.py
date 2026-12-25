"""Unit tests for tokenizers, boundary detectors, pipeline assembly, facade, and CLI."""

from __future__ import annotations

import json
import subprocess
import sys
from collections.abc import Sequence
from pathlib import Path

import pytest

from porul_chunker import (
    Block,
    BlockType,
    BoundaryDetectionError,
    BoundaryDetectorPort,
    ChunkerConfig,
    DocumentIR,
    DocumentParseError,
    PorulChunk,
    PorulChunker,
    TokenizerError,
    TokenizerPort,
    UnsupportedFormatError,
)
from porul_chunker.adapters.detectors import HeuristicBoundaryDetector, OnnxBoundaryDetector
from porul_chunker.adapters.tokenizers import TiktokenTokenizer
from porul_chunker.cli.main import main as cli_main
from porul_chunker.pipeline import ChunkAssembler, split_markdown_table


class _AlwaysSplitDetector:
    """Test detector that emits high split probability on every block after index 0."""

    def predict_boundaries(self, blocks: Sequence[Block]) -> list[float]:
        if not blocks:
            return []
        return [0.0] + [0.95 for _ in blocks[1:]]


class _NeverSplitDetector:
    """Test detector that emits 0.0 everywhere."""

    def predict_boundaries(self, blocks: Sequence[Block]) -> list[float]:
        return [0.0 for _ in blocks]


class _BrokenLengthDetector:
    """Test detector returning mismatched length."""

    def predict_boundaries(self, blocks: Sequence[Block]) -> list[float]:
        return [0.0] if len(blocks) != 1 else []


class _InvalidRangeDetector:
    """Test detector returning out-of-range probability."""

    def predict_boundaries(self, blocks: Sequence[Block]) -> list[float]:
        if not blocks:
            return []
        return [0.0] + [1.5 for _ in blocks[1:]]


class _StubImageSummarizer:
    """Test ImageSummarizerPort verifying bytes + context forwarding."""

    def summarize(self, image_bytes: bytes, context: str = "") -> str:
        return f"Diagram ({len(image_bytes)} bytes) for {context}"


def test_tiktoken_tokenizer_count_and_split() -> None:
    tok = TiktokenTokenizer()
    assert isinstance(tok, TokenizerPort)
    assert tok.encoding_name == "cl100k_base"
    assert tok.count_tokens("") == 0
    assert tok.split_by_tokens("", max_tokens=10) == []

    # Special token strings inside documents must not trigger tiktoken errors.
    special_text = "Example special token <|endoftext|> inside markdown text."
    assert tok.count_tokens(special_text) > 0

    long_text = " ".join(f"token{i}" for i in range(60))
    pieces = tok.split_by_tokens(long_text, max_tokens=15, overlap_tokens=3)
    assert len(pieces) > 1
    assert all(tok.count_tokens(piece) <= 15 for piece in pieces)


def test_tiktoken_tokenizer_errors_on_invalid_encoding_and_bounds() -> None:
    with pytest.raises(TokenizerError):
        TiktokenTokenizer("nonexistent_encoding_xyz")

    with pytest.raises(TokenizerError):
        TiktokenTokenizer("   ")

    tok = TiktokenTokenizer()
    with pytest.raises(TokenizerError):
        tok.split_by_tokens("hello", max_tokens=0)

    with pytest.raises(TokenizerError):
        tok.split_by_tokens("hello", max_tokens=10, overlap_tokens=-1)

    with pytest.raises(TokenizerError):
        tok.split_by_tokens("hello", max_tokens=10, overlap_tokens=10)


def test_heuristic_boundary_detector_behavior() -> None:
    detector = HeuristicBoundaryDetector()
    assert isinstance(detector, BoundaryDetectorPort)
    assert detector.predict_boundaries([]) == []

    blocks = [
        Block(
            block_id="b0",
            block_type=BlockType.HEADING,
            content="Intro",
            level=1,
            heading_path=("Intro",),
        ),
        Block(
            block_id="b1",
            block_type=BlockType.PARAGRAPH,
            content="Body 1.",
            heading_path=("Intro",),
        ),
        Block(
            block_id="b2",
            block_type=BlockType.PARAGRAPH,
            content="Body 2.",
            heading_path=("Intro",),
        ),
        Block(
            block_id="b3",
            block_type=BlockType.HEADING,
            content="Next",
            level=1,
            heading_path=("Next",),
        ),
        Block(
            block_id="b4",
            block_type=BlockType.PARAGRAPH,
            content="Body 3.",
            heading_path=("Next",),
        ),
    ]
    probs = detector.predict_boundaries(blocks)
    assert len(probs) == len(blocks)
    assert probs[0] == 0.0
    assert probs[1] == 0.0  # Heading stays attached to its body
    assert probs[2] < 0.5   # Continuation stays together
    assert probs[3] >= 0.5  # New heading triggers boundary
    assert probs[4] == 0.0  # Next heading stays attached to its body
    assert all(0.0 <= p <= 1.0 for p in probs)

    with pytest.raises(BoundaryDetectionError):
        HeuristicBoundaryDetector(heading_score=1.5)


def test_onnx_boundary_detector_lazy_stub() -> None:
    detector = OnnxBoundaryDetector(model_id_or_path=Path("does/not/exist"))
    assert isinstance(detector, BoundaryDetectorPort)
    assert not detector.is_loaded
    assert detector.predict_boundaries([]) == []

    dummy_blocks = [Block(block_id="b0", block_type=BlockType.PARAGRAPH, content="Hello")]
    with pytest.raises(BoundaryDetectionError):
        detector.predict_boundaries(dummy_blocks)

    # Simulate invalid manual injection to verify typed BoundaryDetectionError guard.
    detector._session = object()
    detector._tokenizer = object()
    assert detector.is_loaded
    assert detector.predict_boundaries(dummy_blocks) == [0.0]

    two_blocks = [
        *dummy_blocks,
        Block(block_id="b1", block_type=BlockType.PARAGRAPH, content="World"),
    ]
    with pytest.raises(BoundaryDetectionError):
        detector.predict_boundaries(two_blocks)


def test_table_splitter_repeats_headers_on_every_subchunk() -> None:
    tok = TiktokenTokenizer()
    header = "| ID | Service | Status | Notes |"
    separator = "| --- | --- | --- | --- |"
    rows = [
        f"| {i:02d} | svc-{i:02d} | healthy | processing payload batch {i} |"
        for i in range(30)
    ]
    table = "\n".join([header, separator, *rows])

    sub_tables = split_markdown_table(table, max_tokens=120, tokenizer=tok)
    assert len(sub_tables) >= 3
    for sub in sub_tables:
        lines = sub.splitlines()
        assert lines[0] == header
        assert lines[1] == separator
        assert len(lines) >= 3
        assert tok.count_tokens(sub) <= 120

    # Reassembling data rows across sub-chunks matches original rows in order.
    collected_rows = [line for sub in sub_tables for line in sub.splitlines()[2:]]
    assert collected_rows == rows


def test_table_splitter_edge_cases() -> None:
    tok = TiktokenTokenizer()
    assert split_markdown_table("   \n ", max_tokens=50, tokenizer=tok) == []

    small_table = "| A | B |\n| --- | --- |\n| 1 | 2 |"
    assert split_markdown_table(small_table, max_tokens=50, tokenizer=tok) == [small_table]

    # Tiny max_tokens where header + row exceeds budget still keeps header + separator.
    tiny_split = split_markdown_table(small_table, max_tokens=8, tokenizer=tok)
    assert len(tiny_split) == 1
    assert tiny_split[0].splitlines()[:2] == ["| A | B |", "| --- | --- |"]


def test_assembler_atomic_code_blocks_even_when_oversized() -> None:
    tok = TiktokenTokenizer()
    code_lines = [f"    value_{i} = compute_step({i}, multiplier={i + 1})" for i in range(60)]
    fenced_code = "```python\ndef run_pipeline() -> None:\n" + "\n".join(code_lines) + "\n```"
    assert tok.count_tokens(fenced_code) > 80

    doc = DocumentIR(
        doc_id="doc-code",
        source="code.md",
        format="markdown",
        blocks=(
            Block(
                block_id="b0",
                block_type=BlockType.HEADING,
                content="Implementation",
                level=1,
                heading_path=("Implementation",),
            ),
            Block(
                block_id="b1",
                block_type=BlockType.CODE,
                content=fenced_code,
                heading_path=("Implementation",),
                language="python",
            ),
        ),
    )
    cfg = ChunkerConfig(min_tokens=16, max_tokens=80)
    assembler = ChunkAssembler(cfg, HeuristicBoundaryDetector(), tok)
    chunks = assembler.assemble(doc)

    code_chunks = [c for c in chunks if c.metadata.has_code]
    assert len(code_chunks) == 1
    assert code_chunks[0].raw_content == fenced_code
    assert code_chunks[0].chunk_type == "code"
    assert code_chunks[0].token_count > 80


def test_assembler_breadcrumb_embed_text_and_toggle() -> None:
    tok = TiktokenTokenizer()
    doc = DocumentIR(
        doc_id="doc-bc",
        source="guide.md",
        format="markdown",
        blocks=(
            Block(
                block_id="b0",
                block_type=BlockType.PARAGRAPH,
                content="Configure retry backoff before deploying to production.",
                heading_path=("H1", "H2"),
            ),
        ),
    )

    with_ctx = ChunkAssembler(
        ChunkerConfig(min_tokens=8, max_tokens=128, include_heading_context=True),
        HeuristicBoundaryDetector(),
        tok,
    ).assemble(doc)
    assert len(with_ctx) == 1
    assert with_ctx[0].embed_text.startswith("[Section: H1 / H2]\n\n")
    assert with_ctx[0].raw_content == "Configure retry backoff before deploying to production."
    assert with_ctx[0].token_count == tok.count_tokens(with_ctx[0].raw_content)

    without_ctx = ChunkAssembler(
        ChunkerConfig(min_tokens=8, max_tokens=128, include_heading_context=False),
        HeuristicBoundaryDetector(),
        tok,
    ).assemble(doc)
    assert without_ctx[0].embed_text == without_ctx[0].raw_content


def test_assembler_min_tokens_merging_and_section_isolation() -> None:
    tok = TiktokenTokenizer()
    # Two tiny paragraphs in Section A, plus one tiny paragraph in Section B.
    doc = DocumentIR(
        doc_id="doc-merge",
        source="merge.md",
        format="markdown",
        blocks=(
            Block(
                block_id="b0",
                block_type=BlockType.PARAGRAPH,
                content="Alpha one two three.",
                heading_path=("Section A",),
            ),
            Block(
                block_id="b1",
                block_type=BlockType.PARAGRAPH,
                content="Beta four five six.",
                heading_path=("Section A",),
            ),
            Block(
                block_id="b2",
                block_type=BlockType.PARAGRAPH,
                content="Gamma seven eight nine.",
                heading_path=("Section B",),
            ),
        ),
    )
    cfg = ChunkerConfig(min_tokens=30, max_tokens=128)
    chunks = ChunkAssembler(cfg, _AlwaysSplitDetector(), tok).assemble(doc)

    # b0 + b1 share Section A and merge; b2 stays isolated in Section B.
    assert len(chunks) == 2
    assert "Alpha one two three." in chunks[0].raw_content
    assert "Beta four five six." in chunks[0].raw_content
    assert chunks[0].metadata.heading_path == ("Section A",)
    assert chunks[1].raw_content == "Gamma seven eight nine."
    assert chunks[1].metadata.heading_path == ("Section B",)


def test_assembler_max_tokens_guard_for_normal_text() -> None:
    tok = TiktokenTokenizer()
    long_para = " ".join(f"sentence_{i}_content" for i in range(120))
    doc = DocumentIR(
        doc_id="doc-max",
        source="long.md",
        format="markdown",
        blocks=(
            Block(
                block_id="b0",
                block_type=BlockType.PARAGRAPH,
                content=long_para,
                heading_path=("Long",),
            ),
        ),
    )
    cfg = ChunkerConfig(min_tokens=16, max_tokens=64, overlap_tokens=8)
    chunks = ChunkAssembler(cfg, HeuristicBoundaryDetector(), tok).assemble(doc)

    assert len(chunks) > 2
    assert all(chunk.token_count <= 64 for chunk in chunks)


def test_assembler_image_placeholder_with_and_without_summarizer() -> None:
    tok = TiktokenTokenizer()
    doc = DocumentIR(
        doc_id="doc-img",
        source="img.md",
        format="markdown",
        has_images=True,
        blocks=(
            Block(
                block_id="b0",
                block_type=BlockType.IMAGE_PLACEHOLDER,
                content="[Image: Architecture diagram]",
                heading_path=("Architecture",),
                metadata={"image_bytes": b"\x89PNGfakebytes"},
            ),
        ),
    )
    cfg = ChunkerConfig(min_tokens=4, max_tokens=128)

    chunks_no_sum = ChunkAssembler(
        cfg,
        HeuristicBoundaryDetector(),
        tok,
        image_summarizer=None,
    ).assemble(doc)
    assert len(chunks_no_sum) == 1
    assert chunks_no_sum[0].raw_content == "[Image: Architecture diagram]"
    assert chunks_no_sum[0].metadata.has_images is True

    chunks_with_sum = ChunkAssembler(
        cfg,
        HeuristicBoundaryDetector(),
        tok,
        image_summarizer=_StubImageSummarizer(),
    ).assemble(doc)
    assert len(chunks_with_sum) == 1
    assert chunks_with_sum[0].raw_content == "[Image: Diagram (13 bytes) for Architecture]"
    assert chunks_with_sum[0].metadata.has_images is True


def test_assembler_rejects_invalid_detector_outputs() -> None:
    tok = TiktokenTokenizer()
    cfg = ChunkerConfig(min_tokens=8, max_tokens=128)
    doc = DocumentIR(
        doc_id="doc-err",
        source="err.md",
        format="markdown",
        blocks=(
            Block(block_id="b0", block_type=BlockType.PARAGRAPH, content="One"),
            Block(block_id="b1", block_type=BlockType.PARAGRAPH, content="Two"),
        ),
    )

    with pytest.raises(BoundaryDetectionError):
        ChunkAssembler(cfg, _BrokenLengthDetector(), tok).assemble(doc)

    with pytest.raises(BoundaryDetectionError):
        ChunkAssembler(cfg, _InvalidRangeDetector(), tok).assemble(doc)


def test_facade_chunk_text_and_chunk_file(tmp_path: Path) -> None:
    sample_md = (
        "# Architecture\n\n"
        "PorulChunker uses hexagonal ports and adapters.\n\n"
        "## Matrix\n\n"
        "| Key | Value |\n"
        "| --- | --- |\n"
        + "\n".join(f"| k{i} | value_{i}_description_payload |" for i in range(25))
        + "\n\n## Code\n\n"
        "```python\ndef hello() -> str:\n    return 'world'\n```\n"
    )
    chunker = PorulChunker(config=ChunkerConfig(min_tokens=16, max_tokens=90))

    text_chunks = chunker.chunk_text(sample_md, format="md")
    assert len(text_chunks) >= 3
    assert any(c.metadata.has_table for c in text_chunks)
    assert any(c.metadata.has_code for c in text_chunks)
    table_chunks = [c for c in text_chunks if c.metadata.has_table]
    assert len(table_chunks) >= 2
    for t_chunk in table_chunks:
        lines = t_chunk.raw_content.splitlines()
        assert lines[0] == "| Key | Value |"
        assert lines[1] == "| --- | --- |"

    md_file = tmp_path / "sample.md"
    md_file.write_text(sample_md, encoding="utf-8")
    file_chunks = chunker.chunk_file(md_file)
    assert len(file_chunks) == len(text_chunks)
    assert all(c.metadata.source == str(md_file) for c in file_chunks)

    assert chunker.chunk_text("   \n", format="md") == []
    with pytest.raises(UnsupportedFormatError):
        chunker.chunk_text("hello", format=".unknown")
    with pytest.raises(DocumentParseError):
        chunker.chunk_file(tmp_path / "missing.md")


def test_cli_json_output_and_subprocess(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    doc_path = tmp_path / "cli_sample.md"
    doc_path.write_text(
        "# CLI Guide\n\nRun the chunker from the command line.\n\n"
        "```bash\npython -m porul_chunker.cli.main file.md --json\n```\n",
        encoding="utf-8",
    )

    exit_code = cli_main([str(doc_path), "--max-tokens", "512", "--json"])
    assert exit_code == 0
    captured = capsys.readouterr()
    payload = json.loads(captured.out)
    assert isinstance(payload, list)
    assert len(payload) >= 1
    validated = [PorulChunk.model_validate(item) for item in payload]
    assert validated[0].embed_text.startswith("[Section: CLI Guide]\n\n")

    # End-to-end module execution check via python -m porul_chunker.cli.main.
    proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "porul_chunker.cli.main",
            str(doc_path),
            "--max-tokens",
            "512",
            "--json",
        ],
        capture_output=True,
        text=True,
        encoding="utf-8",
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    sub_payload = json.loads(proc.stdout)
    assert len(sub_payload) == len(payload)

    missing_code = cli_main([str(tmp_path / "missing.md"), "--json"])
    assert missing_code == 1
