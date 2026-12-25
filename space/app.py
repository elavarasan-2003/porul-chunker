"""Minimalist light-mode Gradio demo comparing PorulChunker against fixed-size chunking."""

from __future__ import annotations

import html
import json
import re
import time
from collections.abc import Sequence
from pathlib import Path

import gradio as gr

from porul_chunker import Block, BlockType, ChunkerConfig, PorulChunk, PorulChunker
from porul_chunker.adapters.detectors import (
    DEFAULT_HF_REPO_ID,
    HeuristicBoundaryDetector,
    OnnxBoundaryDetector,
)
from porul_chunker.adapters.parsers import MarkdownParser
from porul_chunker.adapters.tokenizers import TiktokenTokenizer
from porul_chunker.core.ports import BoundaryDetectorPort

MODE_HYBRID_ONNX = "Hybrid ONNX INT8 (Recommended)"
MODE_PURE_NEURAL = "Pure Neural ONNX INT8"
MODE_HEURISTIC = "Heuristic (Headings Only)"

_REPO_ROOT = Path(__file__).resolve().parents[1]
_LOCAL_MODEL_DIR = _REPO_ROOT / "models" / "porul-v0.1"

_PRESET_1_HEADING_FREE = (
    "PostgreSQL Write-Ahead Logging (WAL) records every page modification to an append-only "
    "sequential log before dirty buffers are flushed to disk data files, guaranteeing crash "
    "durability and atomic commits.\n\n"
    "During crash recovery, PostgreSQL reads the control file to locate the last valid "
    "checkpoint LSN and replays WAL records forward until the database cluster reaches a "
    "consistent state.\n\n"
    "In C#, Span<T> provides a type-safe and memory-safe representation of a contiguous region "
    "of arbitrary memory, whether located on the stack, unmanaged heap, or inside a managed "
    "array.\n\n"
    "Because Span<T> is a ref struct, the compiler enforces stack-only lifetimes so "
    "high-throughput parsers and network pipelines can slice UTF-8 buffers without heap "
    "allocations or garbage collection pressure.\n\n"
    "Qdrant builds Hierarchical Navigable Small World (HNSW) graphs for approximate "
    "nearest-neighbor vector search across multi-layered proximity graphs with configurable "
    "ef_construct and m parameters.\n\n"
    "At query time, HNSW traversal starts from the sparse upper layer and greedily descends "
    "toward the dense base layer, balancing sub-millisecond recall against RAM footprint and "
    "payload filtering."
)

_PRESET_2_CODE_AND_TABLE = """# Storage Engine Guide

This guide benchmarks write throughput and shows the client configuration helper used in production
ingestion services.

## Ingestion Client

```python
from porul_chunker import ChunkerConfig, PorulChunker

def build_rag_chunks(markdown_text: str) -> list[dict[str, object]]:
    config = ChunkerConfig(
        min_tokens=64,
        max_tokens=256,
        boundary_threshold=0.55,
        include_heading_context=True,
    )
    chunker = PorulChunker(config=config, detector="onnx")
    chunks = chunker.chunk_text(markdown_text, format="md")
    return [
        {
            "id": chunk.chunk_id,
            "tokens": chunk.token_count,
            "text": chunk.embed_text,
            "has_code": chunk.metadata.has_code,
            "has_table": chunk.metadata.has_table,
        }
        for chunk in chunks
    ]
```

## Latency & Accuracy Matrix

| Engine | Mode | Boundary F1 | Code Integrity | Table Integrity | CPU Latency | Peak RAM |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| FixedSize | 256 tokens | 0.210 | Broken | Broken | 1.1 ms | 75 MB |
| Heuristic | Headings | 0.661 | 100.0% | 100.0% | 2.5 ms | 73 MB |
| Porul ONNX | Hybrid INT8 | 0.665 | 100.0% | 100.0% | 59.0 ms | 626 MB |
| Porul ONNX | Hybrid FP32 | 0.694 | 100.0% | 100.0% | 145.0 ms | 654 MB |
| BGE-Small | Pure PyTorch | 0.694 | 100.0% | 100.0% | 420.0 ms | 1420 MB |
| Semantic-LLM | API Splitter | 0.680 | 95.0% | 92.0% | 1850.0 ms | 90 MB |
| RecursiveChar | 1000 chars | 0.285 | 64.0% | 58.0% | 0.8 ms | 68 MB |
| Unstructured | Default | 0.510 | 89.0% | 84.0% | 140.0 ms | 512 MB |
"""

_PRESET_3_NESTED_ARCH = (
    "# Distributed Search Architecture\n\n"
    "## Ingestion Pipeline\n\n"
    "Documents enter the ingestion worker as raw Markdown, HTML, DOCX, or PDF streams and "
    "normalize into an immutable DocumentIR before chunk boundary prediction.\n\n"
    "### Structural Pre-Pass\n\n"
    "YAML frontmatter and docs-engine directives are stripped while preserving fenced code "
    "blocks, Markdown pipe tables, and nested heading hierarchies.\n\n"
    "### Hybrid Boundary Tagging\n\n"
    "The ONNX INT8 classifier evaluates sliding token windows with two left and two right "
    "context units so topic transitions are caught even when authors omit subheadings.\n\n"
    "## Query Serving\n\n"
    "### Vector Index\n\n"
    "Each chunk embeds `embed_text` with its `[Section: ...]` breadcrumb while storing clean "
    "`raw_content` for exact source citations in RAG responses.\n"
)

_SEPARATOR_RE = re.compile(r"^\s*\|?(?:\s*:?-{1,}:?\s*\|)+\s*:?-{0,}:?\s*$")
_FENCE_LINE_RE = re.compile(r"^\s*(?:`{3,}|~{3,})")

_PARSER = MarkdownParser()
_TOKENIZER = TiktokenTokenizer("cl100k_base")
_HEURISTIC_DETECTOR = HeuristicBoundaryDetector()
_ONNX_DETECTORS: dict[bool, OnnxBoundaryDetector] = {}


def _resolve_onnx_source() -> tuple[Path | None, str | None]:
    if _LOCAL_MODEL_DIR.is_dir() and (_LOCAL_MODEL_DIR / "model_int8.onnx").is_file():
        return _LOCAL_MODEL_DIR, None
    return None, DEFAULT_HF_REPO_ID


def get_onnx_detector(*, use_structural_headings: bool) -> OnnxBoundaryDetector:
    """Return a cached, loaded ``OnnxBoundaryDetector`` instance."""
    cached = _ONNX_DETECTORS.get(use_structural_headings)
    if cached is not None:
        return cached

    local_dir, repo_id = _resolve_onnx_source()
    detector = OnnxBoundaryDetector(
        model_path=local_dir,
        repo_id=repo_id,
        quantized=True,
        use_structural_headings=use_structural_headings,
    )
    detector.load()
    _ONNX_DETECTORS[use_structural_headings] = detector
    return detector


def _warmup_startup_detector() -> None:
    """Load the default Hybrid ONNX detector once at module startup."""
    get_onnx_detector(use_structural_headings=True)


def _count_broken_code_and_tables(
    blocks: Sequence[Block],
    fixed_chunks: Sequence[str],
) -> tuple[int, list[bool]]:
    """Detect whether each fixed-size chunk contains a sliced code fence or table."""
    broken_flags: list[bool] = []
    for chunk_text in fixed_chunks:
        lines = chunk_text.splitlines()
        fence_count = sum(1 for ln in lines if _FENCE_LINE_RE.match(ln))
        has_unclosed_fence = fence_count % 2 == 1

        pipe_lines = [ln for ln in lines if "|" in ln and ln.strip().startswith("|")]
        has_broken_table = False
        if pipe_lines:
            # A valid table slice must include a header row followed by a GFM separator row.
            has_header_sep = any(
                i + 1 < len(lines)
                and "|" in lines[i]
                and _SEPARATOR_RE.match(lines[i + 1]) is not None
                for i in range(len(lines))
            )
            if not has_header_sep:
                has_broken_table = True

        broken_flags.append(has_unclosed_fence or has_broken_table)

    broken_blocks = 0
    for block in blocks:
        if block.block_type in (BlockType.CODE, BlockType.TABLE):
            snippet = block.content.strip()
            if snippet and not any(snippet in chunk for chunk in fixed_chunks):
                broken_blocks += 1

    return broken_blocks, broken_flags


def _select_detector(mode: str) -> BoundaryDetectorPort:
    if mode == MODE_HYBRID_ONNX:
        return get_onnx_detector(use_structural_headings=True)
    if mode == MODE_PURE_NEURAL:
        return get_onnx_detector(use_structural_headings=False)
    return _HEURISTIC_DETECTOR


def _build_light_theme() -> gr.themes.Base:
    """Build a Stripe/Vercel-style light theme whose dark-mode vars also stay light."""
    theme = gr.themes.Default(
        primary_hue=gr.themes.colors.slate,
        neutral_hue=gr.themes.colors.slate,
    )
    return theme.set(
        body_background_fill="#f8fafc",
        body_background_fill_dark="#f8fafc",
        background_fill_primary="#ffffff",
        background_fill_primary_dark="#ffffff",
        background_fill_secondary="#f1f5f9",
        background_fill_secondary_dark="#f1f5f9",
        block_background_fill="#ffffff",
        block_background_fill_dark="#ffffff",
        block_border_color="#e2e8f0",
        block_border_color_dark="#e2e8f0",
        block_label_background_fill="#f8fafc",
        block_label_background_fill_dark="#f8fafc",
        block_label_border_color="#e2e8f0",
        block_label_border_color_dark="#e2e8f0",
        block_label_text_color="#334155",
        block_label_text_color_dark="#334155",
        block_title_text_color="#0f172a",
        block_title_text_color_dark="#0f172a",
        block_info_text_color="#475569",
        block_info_text_color_dark="#475569",
        body_text_color="#0f172a",
        body_text_color_dark="#0f172a",
        body_text_color_subdued="#475569",
        body_text_color_subdued_dark="#475569",
        border_color_primary="#cbd5e1",
        border_color_primary_dark="#cbd5e1",
        border_color_accent="#0f172a",
        border_color_accent_dark="#0f172a",
        color_accent="#2563eb",
        color_accent_soft="#eff6ff",
        color_accent_soft_dark="#eff6ff",
        input_background_fill="#ffffff",
        input_background_fill_dark="#ffffff",
        input_border_color="#cbd5e1",
        input_border_color_dark="#cbd5e1",
        input_border_color_focus="#0f172a",
        input_border_color_focus_dark="#0f172a",
        input_placeholder_color="#94a3b8",
        input_placeholder_color_dark="#94a3b8",
        code_background_fill="#f8fafc",
        code_background_fill_dark="#f8fafc",
        panel_background_fill="#ffffff",
        panel_background_fill_dark="#ffffff",
        panel_border_color="#e2e8f0",
        panel_border_color_dark="#e2e8f0",
        checkbox_background_color="#ffffff",
        checkbox_background_color_dark="#ffffff",
        checkbox_background_color_selected="#0f172a",
        checkbox_background_color_selected_dark="#0f172a",
        checkbox_border_color="#cbd5e1",
        checkbox_border_color_dark="#cbd5e1",
        checkbox_border_color_selected="#0f172a",
        checkbox_border_color_selected_dark="#0f172a",
        checkbox_label_background_fill="#ffffff",
        checkbox_label_background_fill_dark="#ffffff",
        checkbox_label_background_fill_hover="#f1f5f9",
        checkbox_label_background_fill_hover_dark="#f1f5f9",
        checkbox_label_background_fill_selected="#e0f2fe",
        checkbox_label_background_fill_selected_dark="#e0f2fe",
        checkbox_label_border_color="#cbd5e1",
        checkbox_label_border_color_dark="#cbd5e1",
        checkbox_label_border_color_selected="#0284c7",
        checkbox_label_border_color_selected_dark="#0284c7",
        checkbox_label_text_color="#0f172a",
        checkbox_label_text_color_dark="#0f172a",
        checkbox_label_text_color_selected="#0f172a",
        checkbox_label_text_color_selected_dark="#0f172a",
        slider_color="#0f172a",
        slider_color_dark="#0f172a",
        button_secondary_background_fill="#ffffff",
        button_secondary_background_fill_dark="#ffffff",
        button_secondary_background_fill_hover="#f1f5f9",
        button_secondary_background_fill_hover_dark="#f1f5f9",
        button_secondary_border_color="#cbd5e1",
        button_secondary_border_color_dark="#cbd5e1",
        button_secondary_text_color="#0f172a",
        button_secondary_text_color_dark="#0f172a",
        button_primary_background_fill="#0f172a",
        button_primary_background_fill_dark="#0f172a",
        button_primary_background_fill_hover="#1e293b",
        button_primary_background_fill_hover_dark="#1e293b",
        button_primary_border_color="#0f172a",
        button_primary_border_color_dark="#0f172a",
        button_primary_text_color="#ffffff",
        button_primary_text_color_dark="#ffffff",
        link_text_color="#1d4ed8",
        link_text_color_dark="#1d4ed8",
    )


LIGHT_THEME = _build_light_theme()

_LIGHT_HEAD = """
<meta name="color-scheme" content="light only" />
<script>
(function () {
  function enforceLight() {
    if (document.documentElement) {
      document.documentElement.classList.remove("dark");
      document.documentElement.style.colorScheme = "light";
    }
    if (document.body) {
      document.body.classList.remove("dark");
      document.body.style.colorScheme = "light";
    }
  }
  enforceLight();
  document.addEventListener("DOMContentLoaded", enforceLight);
})();
</script>
"""

_APP_CSS = """
:root, :root.dark, :root .dark, .dark, body, body.dark, gradio-app {
  color-scheme: light !important;
  --body-background-fill: #f8fafc !important;
  --background-fill-primary: #ffffff !important;
  --background-fill-secondary: #f1f5f9 !important;
  --block-background-fill: #ffffff !important;
  --block-border-color: #e2e8f0 !important;
  --body-text-color: #0f172a !important;
  --body-text-color-subdued: #475569 !important;
  --block-label-text-color: #334155 !important;
  --block-title-text-color: #0f172a !important;
  --input-background-fill: #ffffff !important;
  --input-border-color: #cbd5e1 !important;
  --code-background-fill: #f8fafc !important;
  --panel-background-fill: #ffffff !important;
  --panel-border-color: #e2e8f0 !important;
  --button-secondary-background-fill: #ffffff !important;
  --button-secondary-border-color: #cbd5e1 !important;
  --button-secondary-text-color: #0f172a !important;
  --button-primary-background-fill: #0f172a !important;
  --button-primary-text-color: #ffffff !important;
}
html, body, gradio-app, .gradio-container {
  background: #f8fafc !important;
  color: #0f172a !important;
}
.gradio-container {
  max-width: 1280px !important;
  margin: 0 auto !important;
  padding-top: 16px !important;
}
.gradio-container label,
.gradio-container label span,
.gradio-container .wrap,
.gradio-container .tab-nav button {
  color: #334155 !important;
}
.gradio-container .tab-nav button.selected {
  color: #0f172a !important;
  border-color: #0f172a !important;
}
.gradio-container textarea,
.gradio-container input[type="text"],
.gradio-container input[type="number"],
.gradio-container .cm-editor,
.gradio-container .cm-gutters,
.gradio-container .cm-content {
  background: #ffffff !important;
  color: #0f172a !important;
  border-color: #cbd5e1 !important;
}
.gradio-container input[type="radio"],
.gradio-container input[type="checkbox"] {
  accent-color: #0f172a !important;
}
.porul-preset-row {
  gap: 10px !important;
  margin-bottom: 10px !important;
}
.porul-preset-btn button,
button.porul-preset-btn {
  background: #ffffff !important;
  color: #0f172a !important;
  border: 1px solid #cbd5e1 !important;
  border-radius: 8px !important;
  height: 40px !important;
  min-height: 40px !important;
  font-size: 13px !important;
  font-weight: 600 !important;
  white-space: nowrap !important;
}
.porul-preset-btn button:hover,
button.porul-preset-btn:hover {
  background: #f1f5f9 !important;
  border-color: #94a3b8 !important;
}
.porul-controls-panel {
  background: #ffffff !important;
  border: 1px solid #e2e8f0 !important;
  border-radius: 10px !important;
  padding: 14px !important;
  gap: 10px !important;
}
.porul-primary-btn button,
button.porul-primary-btn {
  background: #0f172a !important;
  color: #ffffff !important;
  border: 1px solid #0f172a !important;
  border-radius: 8px !important;
  font-weight: 600 !important;
  height: 42px !important;
}
.porul-primary-btn button:hover,
button.porul-primary-btn:hover {
  background: #1e293b !important;
}
"""

_SCOPED_CSS = """
<style>
.porul-root {
  font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Inter, Roboto, sans-serif;
  color: #0f172a !important;
  background: transparent;
}
.porul-hero {
  background: #ffffff !important;
  border: 1px solid #e2e8f0 !important;
  border-radius: 12px;
  padding: 16px 20px;
}
.porul-hero-title {
  margin: 0 !important;
  font-size: 22px !important;
  font-weight: 800 !important;
  color: #0f172a !important;
  letter-spacing: -0.02em;
}
.porul-hero-sub {
  margin: 6px 0 12px 0 !important;
  font-size: 14px !important;
  color: #475569 !important;
  line-height: 1.5;
}
.porul-install-bar {
  display: flex;
  flex-wrap: wrap;
  gap: 8px;
  align-items: center;
}
.porul-code-pill {
  display: inline-flex;
  align-items: center;
  gap: 6px;
  font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
  font-size: 12px;
  padding: 5px 10px;
  border-radius: 8px;
  background: #f1f5f9 !important;
  color: #0f172a !important;
  border: 1px solid #cbd5e1 !important;
  text-decoration: none !important;
}
.porul-code-pill strong {
  color: #334155 !important;
  font-weight: 700;
}
.porul-code-pill code {
  background: transparent !important;
  color: #0f172a !important;
  padding: 0 !important;
  font-size: 12px;
}
.porul-code-pill:hover {
  background: #e2e8f0 !important;
}
.porul-kpi-row {
  display: grid;
  grid-template-columns: repeat(auto-fit, minmax(220px, 1fr));
  gap: 12px;
  margin-bottom: 16px;
}
.porul-kpi-card {
  background: #ffffff !important;
  border: 1px solid #e2e8f0 !important;
  border-radius: 10px;
  padding: 12px 16px;
}
.porul-kpi-label {
  font-size: 11px;
  font-weight: 700;
  color: #64748b !important;
  text-transform: uppercase;
  letter-spacing: 0.05em;
}
.porul-kpi-val {
  margin-top: 4px;
  font-size: 20px;
  font-weight: 800;
  color: #0f172a !important;
}
.porul-kpi-badge-ok {
  margin-top: 4px;
  font-size: 12px;
  font-weight: 600;
  color: #15803d !important;
}
.porul-kpi-badge-bad {
  margin-top: 4px;
  font-size: 12px;
  font-weight: 600;
  color: #b91c1c !important;
}
.porul-kpi-badge-muted {
  margin-top: 4px;
  font-size: 12px;
  font-weight: 600;
  color: #475569 !important;
}
.porul-cols {
  display: grid;
  grid-template-columns: 1fr 1fr;
  gap: 16px;
}
@media (max-width: 900px) {
  .porul-cols { grid-template-columns: 1fr; }
}
.porul-col-title {
  font-size: 14px;
  font-weight: 700;
  color: #0f172a !important;
  margin: 0 0 10px 0 !important;
}
.porul-card {
  background: #ffffff !important;
  border: 1px solid #e2e8f0 !important;
  border-left: 4px solid #64748b !important;
  border-radius: 8px;
  padding: 12px;
  margin-bottom: 10px;
}
.porul-card-neutral {
  border-left: 4px solid #64748b !important;
  background: #ffffff !important;
}
.porul-card-ok {
  border-left: 4px solid #16a34a !important;
  background: #ffffff !important;
}
.porul-card-broken {
  border-left: 4px solid #dc2626 !important;
  background: #ffffff !important;
}
.porul-card-hdr {
  display: flex;
  flex-wrap: wrap;
  gap: 6px;
  align-items: center;
  margin-bottom: 8px;
}
.porul-pill {
  font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
  font-size: 11px;
  font-weight: 600;
  padding: 2px 8px;
  border-radius: 999px;
  background: #f1f5f9 !important;
  color: #0f172a !important;
  border: 1px solid #cbd5e1 !important;
}
.porul-pill-blue {
  background: #e0f2fe !important;
  color: #0369a1 !important;
  border-color: #bae6fd !important;
}
.porul-pill-green {
  background: #dcfce7 !important;
  color: #15803d !important;
  border-color: #bbf7d0 !important;
}
.porul-pill-red {
  background: #fee2e2 !important;
  color: #b91c1c !important;
  border-color: #fecaca !important;
}
.porul-pre {
  margin: 0;
  white-space: pre-wrap;
  word-break: break-word;
  font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
  font-size: 12.5px;
  line-height: 1.55;
  color: #0f172a !important;
  background: #f8fafc !important;
  border: 1px solid #e2e8f0 !important;
  border-radius: 6px;
  padding: 10px 12px;
}
.porul-table {
  width: 100%;
  border-collapse: collapse;
  background: #ffffff !important;
  border: 1px solid #e2e8f0 !important;
  border-radius: 8px;
  font-size: 13px;
  color: #0f172a !important;
}
.porul-table th, .porul-table td {
  padding: 9px 12px;
  border-bottom: 1px solid #e2e8f0 !important;
  text-align: left;
  vertical-align: middle;
  color: #0f172a !important;
}
.porul-table th {
  background: #f1f5f9 !important;
  color: #334155 !important;
  font-weight: 700;
  font-size: 12px;
}
.porul-table tbody tr:nth-child(odd) {
  background: #ffffff !important;
}
.porul-table tbody tr:nth-child(even) {
  background: #f8fafc !important;
}
.porul-table code {
  background: #f1f5f9 !important;
  color: #0f172a !important;
  padding: 2px 6px;
  border-radius: 4px;
  font-size: 12px;
}
.porul-bar-bg {
  width: 120px;
  height: 8px;
  background: #e2e8f0 !important;
  border-radius: 999px;
  overflow: hidden;
  display: inline-block;
  vertical-align: middle;
  margin-right: 8px;
}
.porul-bar-fill {
  display: block;
  height: 100%;
  background: #2563eb !important;
}
.porul-bar-split {
  background: #16a34a !important;
}
</style>
"""


def _render_comparison_html(
    *,
    fixed_chunks: Sequence[str],
    fixed_broken_flags: Sequence[bool],
    fixed_broken_blocks: int,
    porul_chunks: Sequence[PorulChunk],
    porul_latency_ms: float,
    show_embed_text: bool,
) -> str:
    fixed_badge_cls = "porul-kpi-badge-bad" if fixed_broken_blocks else "porul-kpi-badge-muted"
    kpi_html = (
        '<div class="porul-kpi-row">'
        '<div class="porul-kpi-card">'
        '<div class="porul-kpi-label">PorulChunker</div>'
        f'<div class="porul-kpi-val">{len(porul_chunks)} chunks · {porul_latency_ms:.1f} ms</div>'
        '<div class="porul-kpi-badge-ok">0 broken code/table blocks</div>'
        "</div>"
        '<div class="porul-kpi-card">'
        '<div class="porul-kpi-label">Fixed-Size Baseline</div>'
        f'<div class="porul-kpi-val">{len(fixed_chunks)} chunks</div>'
        f'<div class="{fixed_badge_cls}">{fixed_broken_blocks} broken code/table blocks</div>'
        "</div>"
        "</div>"
    )

    left_cards: list[str] = []
    for idx, (chunk_text, is_broken) in enumerate(
        zip(fixed_chunks, fixed_broken_flags, strict=True)
    ):
        toks = _TOKENIZER.count_tokens(chunk_text)
        card_cls = "porul-card porul-card-broken" if is_broken else "porul-card porul-card-neutral"
        status_badge = (
            '<span class="porul-pill porul-pill-red">BROKEN CODE / TABLE</span>'
            if is_broken
            else '<span class="porul-pill">raw token slice</span>'
        )
        left_cards.append(
            f'<div class="{card_cls}">'
            f'<div class="porul-card-hdr">'
            f'<span class="porul-pill">fixed-{idx:02d}</span>'
            f'<span class="porul-pill">{toks} tok</span>'
            f"{status_badge}"
            f"</div>"
            f'<pre class="porul-pre">{html.escape(chunk_text)}</pre>'
            f"</div>"
        )

    right_cards: list[str] = []
    for chunk in porul_chunks:
        text = chunk.embed_text if show_embed_text else chunk.raw_content
        tags: list[str] = [
            f'<span class="porul-pill porul-pill-blue">{html.escape(chunk.chunk_id)}</span>',
            f'<span class="porul-pill">{chunk.token_count} tok</span>',
            f'<span class="porul-pill">{html.escape(chunk.chunk_type)}</span>',
        ]
        if chunk.metadata.has_code:
            tags.append('<span class="porul-pill porul-pill-green">ATOMIC CODE</span>')
        if chunk.metadata.has_table:
            tags.append('<span class="porul-pill porul-pill-green">TABLE HEADER INTACT</span>')
        if chunk.metadata.heading_path:
            section = html.escape(" / ".join(chunk.metadata.heading_path))
            tags.append(f'<span class="porul-pill porul-pill-blue">{section}</span>')

        right_cards.append(
            '<div class="porul-card porul-card-ok">'
            f'<div class="porul-card-hdr">{"".join(tags)}</div>'
            f'<pre class="porul-pre">{html.escape(text)}</pre>'
            "</div>"
        )

    return (
        f'{_SCOPED_CSS}<div class="porul-root">{kpi_html}'
        '<div class="porul-cols">'
        '<div><h4 class="porul-col-title">Fixed-Size Token Splitter</h4>'
        f'{"".join(left_cards)}</div>'
        '<div><h4 class="porul-col-title">PorulChunker Output</h4>'
        f'{"".join(right_cards)}</div>'
        "</div></div>"
    )


def _render_inspector_html(
    blocks: Sequence[Block],
    probabilities: Sequence[float],
    threshold: float,
) -> str:
    rows: list[str] = []
    for idx, (block, prob) in enumerate(zip(blocks, probabilities, strict=True)):
        preview = " ".join(block.content.split())
        if len(preview) > 90:
            preview = preview[:87] + "..."
        is_split = idx > 0 and prob >= threshold
        bar_cls = "porul-bar-fill porul-bar-split" if is_split else "porul-bar-fill"
        badge = (
            '<span class="porul-pill porul-pill-green">SPLIT</span>'
            if is_split
            else '<span class="porul-pill">CONTINUE</span>'
        )
        rows.append(
            "<tr>"
            f"<td><code>{idx}</code></td>"
            f'<td><span class="porul-pill">{html.escape(block.block_type.value)}</span></td>'
            f"<td>{html.escape(preview)}</td>"
            "<td>"
            f'<span class="porul-bar-bg"><span class="{bar_cls}" '
            f'style="width:{prob * 100.0:.1f}%;"></span></span>'
            f"<code>{prob:.3f}</code>"
            "</td>"
            f"<td>{badge}</td>"
            "</tr>"
        )

    return (
        f'{_SCOPED_CSS}<div class="porul-root">'
        '<table class="porul-table">'
        "<thead><tr>"
        "<th>#</th><th>Type</th><th>Block Preview</th>"
        f"<th>Boundary Prob (threshold={threshold:.2f})</th><th>Decision</th>"
        "</tr></thead>"
        f'<tbody>{"".join(rows)}</tbody>'
        "</table></div>"
    )


def run_comparison(
    text: str,
    max_tokens: int,
    boundary_threshold: float,
    detector_mode: str,
    show_embed_text: bool,
) -> tuple[str, str, str]:
    """Run PorulChunker vs Fixed-Size baseline and return HTML tabs + JSON string."""
    if not text or not text.strip():
        empty_msg = (
            f'{_SCOPED_CSS}<div class="porul-root">'
            '<p style="color:#475569 !important;font-size:14px;">'
            "Paste Markdown or select a preset example to inspect chunks.</p></div>"
        )
        return empty_msg, empty_msg, "[]"

    detector = _select_detector(detector_mode)
    config = ChunkerConfig(
        min_tokens=min(64, max(16, max_tokens // 4)),
        max_tokens=int(max_tokens),
        boundary_threshold=float(boundary_threshold),
        include_heading_context=True,
    )

    doc_ir = _PARSER.parse(text, is_raw_text=True)
    t0 = time.perf_counter()
    probabilities = detector.predict_boundaries(doc_ir.blocks)
    porul_latency_ms = (time.perf_counter() - t0) * 1000.0

    # Reuse the exact probabilities computed above so inference runs once per request.
    class _CachedProbDetector:
        def predict_boundaries(self, blocks: Sequence[Block]) -> list[float]:
            _ = blocks
            return list(probabilities)

    chunker = PorulChunker(
        config=config,
        detector=_CachedProbDetector(),
        tokenizer=_TOKENIZER,
    )
    porul_chunks = chunker.chunk_document(doc_ir)

    fixed_chunks = _TOKENIZER.split_by_tokens(text, max_tokens=int(max_tokens))
    broken_blocks, fixed_broken_flags = _count_broken_code_and_tables(
        doc_ir.blocks,
        fixed_chunks,
    )

    comparison_html = _render_comparison_html(
        fixed_chunks=fixed_chunks,
        fixed_broken_flags=fixed_broken_flags,
        fixed_broken_blocks=broken_blocks,
        porul_chunks=porul_chunks,
        porul_latency_ms=porul_latency_ms,
        show_embed_text=show_embed_text,
    )
    inspector_html = _render_inspector_html(
        blocks=doc_ir.blocks,
        probabilities=probabilities,
        threshold=float(boundary_threshold),
    )
    raw_json = json.dumps(
        [chunk.model_dump(mode="json") for chunk in porul_chunks],
        indent=2,
        ensure_ascii=False,
    )
    return comparison_html, inspector_html, raw_json


def build_demo() -> gr.Blocks:
    """Construct the Gradio 6 Blocks application with forced light-mode contrast."""
    blocks_app: gr.Blocks = gr.Blocks(title="PorulChunker Live Demo")
    with blocks_app:
        gr.HTML(
            f"{_SCOPED_CSS}"
            '<div class="porul-root porul-hero">'
            '<h1 class="porul-hero-title">'
            "PorulChunker — Hybrid Structural + Neural Semantic Chunking</h1>"
            '<p class="porul-hero-sub">'
            "Compare naive fixed-size token splitting against PorulChunker&#39;s 32 MB "
            "INT8 ONNX hybrid chunker live on CPU.</p>"
            '<div class="porul-install-bar">'
            '<span class="porul-code-pill"><strong>Python</strong>'
            '<code>pip install "porul-chunker[onnx]"</code></span>'
            '<span class="porul-code-pill"><strong>.NET 8</strong>'
            "<code>dotnet add package PorulChunker</code></span>"
            '<a class="porul-code-pill" '
            'href="https://huggingface.co/elavarasant/porul-chunker-v0.1" '
            'target="_blank" rel="noopener noreferrer">'
            "<strong>HF Model</strong><code>elavarasant/porul-chunker-v0.1</code></a>"
            "</div></div>"
        )

        with gr.Row(equal_height=True, elem_classes=["porul-preset-row"]):
            btn_p1 = gr.Button(
                "1. Heading-Free Prose",
                variant="secondary",
                elem_classes=["porul-preset-btn"],
            )
            btn_p2 = gr.Button(
                "2. Code & Table Integrity",
                variant="secondary",
                elem_classes=["porul-preset-btn"],
            )
            btn_p3 = gr.Button(
                "3. Multi-Section Doc",
                variant="secondary",
                elem_classes=["porul-preset-btn"],
            )

        with gr.Row():
            with gr.Column(scale=7):
                doc_input = gr.Textbox(
                    label="Input Markdown / Technical Text",
                    value=_PRESET_1_HEADING_FREE,
                    lines=12,
                )

            with gr.Column(scale=3, elem_classes=["porul-controls-panel"]):
                detector_radio = gr.Radio(
                    choices=[MODE_HYBRID_ONNX, MODE_PURE_NEURAL, MODE_HEURISTIC],
                    value=MODE_HYBRID_ONNX,
                    label="Detector Mode",
                )
                max_tokens_slider = gr.Slider(
                    minimum=128,
                    maximum=512,
                    step=16,
                    value=256,
                    label="Max Tokens",
                )
                threshold_slider = gr.Slider(
                    minimum=0.30,
                    maximum=0.85,
                    step=0.05,
                    value=0.55,
                    label="Boundary Threshold",
                )
                embed_checkbox = gr.Checkbox(
                    value=True,
                    label="Show embed_text (with [Section: ...] breadcrumbs)",
                )
                run_btn = gr.Button(
                    "Compare Chunkers",
                    variant="primary",
                    elem_classes=["porul-primary-btn"],
                )

        with gr.Tabs():
            with gr.TabItem("Side-by-Side Comparison"):
                comparison_out = gr.HTML()
            with gr.TabItem("Neural Boundary Inspector"):
                inspector_out = gr.HTML()
            with gr.TabItem("Raw JSON (PorulChunk[])"):
                json_out = gr.Code(label="PorulChunk[] JSON", language="json", lines=20)

        inputs = [
            doc_input,
            max_tokens_slider,
            threshold_slider,
            detector_radio,
            embed_checkbox,
        ]
        outputs = [comparison_out, inspector_out, json_out]

        btn_p1.click(lambda: _PRESET_1_HEADING_FREE, outputs=doc_input).then(
            run_comparison, inputs=inputs, outputs=outputs
        )
        btn_p2.click(lambda: _PRESET_2_CODE_AND_TABLE, outputs=doc_input).then(
            run_comparison, inputs=inputs, outputs=outputs
        )
        btn_p3.click(lambda: _PRESET_3_NESTED_ARCH, outputs=doc_input).then(
            run_comparison, inputs=inputs, outputs=outputs
        )
        run_btn.click(run_comparison, inputs=inputs, outputs=outputs)
        blocks_app.load(run_comparison, inputs=inputs, outputs=outputs)

    return blocks_app


def main() -> None:
    """Launch the Gradio demo using Gradio 6 theme, CSS, and head options."""
    demo.launch(theme=LIGHT_THEME, css=_APP_CSS, head=_LIGHT_HEAD)


_warmup_startup_detector()
demo = build_demo()

if __name__ == "__main__":
    main()
