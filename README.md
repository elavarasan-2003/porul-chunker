# porul-chunker

[![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue.svg)](https://www.python.org/downloads/)
[![License: Apache-2.0](https://img.shields.io/badge/License-Apache_2.0-green.svg)](https://opensource.org/licenses/Apache-2.0)
[![Hugging Face Model](https://img.shields.io/badge/HuggingFace-elavarasant%2Fporul--chunker--v0.1-yellow.svg)](https://huggingface.co/elavarasant/porul-chunker-v0.1)

Structure-aware, adaptive RAG chunking library powered by **Hexagonal Architecture** and a **32.3 MB INT8 ONNX** semantic boundary detector—with **zero PyTorch or `transformers` runtime dependencies**.

## Quickstart

### Install

```bash
pip install "porul-chunker[onnx]"
```

Optional document format extras (`pdf`, `html`, `docx`, or `all`):

```bash
pip install "porul-chunker[all]"
```

### Python API

```python
from porul_chunker import PorulChunker

# Automatically pulls only the quantized INT8 ONNX bundle (~34 MB) from Hugging Face Hub
chunker = PorulChunker(detector="onnx")

chunks = chunker.chunk_text(
    "PostgreSQL WAL ensures crash safety...\n\nC# Span<T> enables zero-copy slicing...",
    format="md",
)

for chunk in chunks:
    print(chunk.chunk_id, chunk.token_count, chunk.embed_text[:80])
```

### CLI

```bash
porul-chunk path/to/document.md --model-path models/porul-v0.1 --max-tokens 512 --json
```

## Why Porul Chunker?

- **Hybrid Structural + Neural INT8 Boundary Detection**: Combines deterministic `DocumentIR` heading signals with a fine-tuned `BAAI/bge-small-en-v1.5` sliding-window ONNX classifier so topic shifts are caught even in heading-free prose.
- **Atomic Code Blocks**: Fenced code blocks (` ``` ` / `~~~`) are never sliced mid-function.
- **Table Header Repetition**: Oversized Markdown tables split cleanly row-by-row while repeating the header and separator row at the top of every sub-chunk.
- **Contextual Breadcrumbs**: `embed_text` automatically prepends `[Section: H1 / H2]` hierarchy prefixes while keeping `raw_content` untouched for display/citations.
- **Zero Heavy ML Runtime**: Inference runs on CPU via `onnxruntime` + Rust `tokenizers` + `huggingface-hub` (~34 MB selective INT8 download, no `torch` or `transformers`).

## Hexagonal Architecture

```text
core/        Immutable Domain IR (DocumentIR, Block, PorulChunk), ChunkerConfig,
             Typed Exceptions, @runtime_checkable Ports, ParserRegistry
             (zero third-party parser/ML imports — stdlib + pydantic only)
adapters/    Parsers (Markdown, HTML, DOCX, PDF), Detectors (Heuristic, ONNX),
             Tokenizers (tiktoken)
pipeline/    Table splitter, chunk assembler, PorulChunker facade
cli/         porul-chunk CLI entrypoint
```

## Head-to-Head Benchmark (`test.jsonl`)

Evaluated on `126` unseen technical documentation files (`3,758` units, `535` heading-dropped boundaries, `547` code/table blocks) on Windows CPU (`threads=2`, `max_batch_size=4`):

| Strategy | Boundary F1 | Precision | Recall | Heading-Dropped Recall | Code & Table Integrity | CPU Latency (ms/doc) | Throughput (tok/s) | Model Size (MB) | Peak RAM (MB) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| FixedSize (512 tokens) | 0.2101 | 0.4757 | 0.1348 | 0.1290 | 87.2% | 1.07 | 1429955.9 | 0.00 | 74.9 |
| Heuristic (Headings-only) | 0.6605 | 1.0000 | 0.4931 | 0.0374 | 100.0% | 2.49 | 610878.0 | 0.00 | 73.4 |
| Porul Hybrid INT8 | 0.6647 | 0.6555 | 0.6742 | 0.3813 | 100.0% | 1309.05 | 1161.3 | 32.27 | 626.4 |
| Porul Hybrid FP32 | 0.6944 | 0.7248 | 0.6663 | 0.3664 | 100.0% | 3297.25 | 461.0 | 126.94 | 654.2 |

## Roadmap

- **`v0.1.0`** *(Current)*: Python library (`porul-chunker`), Hexagonal core, Markdown/HTML/DOCX/PDF adapters, `PorulChunker` pipeline + CLI, and ONNX INT8/FP32 Hub integration (`elavarasant/porul-chunker-v0.1`).
- **`v0.1.x`**: Cross-ecosystem `.NET` NuGet SDK sharing the same ONNX weights and `vocab.txt` (`Microsoft.ML.Tokenizers.BertTokenizer`).
- **`v0.2.0`**: Multimodal image summarization and scanned-PDF OCR pipelines via `ImageSummarizerPort`.
