"""Command-line interface for porul-chunker."""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence
from pathlib import Path

from pydantic import ValidationError

from porul_chunker.adapters.detectors import OnnxBoundaryDetector
from porul_chunker.core.config import ChunkerConfig
from porul_chunker.core.exceptions import PorulChunkerError
from porul_chunker.pipeline.facade import PorulChunker


def build_parser() -> argparse.ArgumentParser:
    """Construct the CLI argument parser for ``porul_chunker.cli.main``."""
    parser = argparse.ArgumentParser(
        prog="porul-chunker",
        description="Structure-aware RAG document chunking CLI.",
    )
    parser.add_argument(
        "file",
        type=Path,
        help="Path to the document file to chunk.",
    )
    parser.add_argument(
        "--min-tokens",
        type=int,
        default=64,
        help="Minimum target token count for merged chunks (default: 64).",
    )
    parser.add_argument(
        "--max-tokens",
        type=int,
        default=512,
        help="Maximum token count per normal text/table chunk (default: 512).",
    )
    parser.add_argument(
        "--overlap-tokens",
        type=int,
        default=0,
        help="Token overlap when splitting oversized prose blocks (default: 0).",
    )
    parser.add_argument(
        "--boundary-threshold",
        type=float,
        default=None,
        help=(
            "Boundary probability threshold in [0.0, 1.0] "
            "(defaults to porul_config.json optimal_threshold when --model-path is set, else 0.5)."
        ),
    )
    parser.add_argument(
        "--model-path",
        type=Path,
        default=None,
        help="Optional local ONNX model directory (e.g. models/porul-v0.1).",
    )
    parser.add_argument(
        "--no-quantized",
        action="store_true",
        help="Use FP32 model.onnx instead of model_int8.onnx when --model-path is set.",
    )
    parser.add_argument(
        "--tokenizer",
        type=str,
        default="cl100k_base",
        help="Tiktoken encoding name (default: cl100k_base).",
    )
    parser.add_argument(
        "--no-heading-context",
        action="store_true",
        help="Omit [Section: ...] heading breadcrumbs from embed_text.",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        dest="as_json",
        help="Emit chunks as a JSON array using PorulChunk.model_dump(mode='json').",
    )
    parser.add_argument(
        "-o",
        "--output",
        type=Path,
        default=None,
        help="Optional output file path (UTF-8). Writes to stdout if omitted.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint returning an OS exit status code."""
    parser = build_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)

    try:
        onnx_detector: OnnxBoundaryDetector | None = None
        if args.model_path is not None:
            onnx_detector = OnnxBoundaryDetector(
                model_path=args.model_path,
                quantized=not args.no_quantized,
            )
            threshold = (
                args.boundary_threshold
                if args.boundary_threshold is not None
                else onnx_detector.optimal_threshold
            )
        else:
            threshold = args.boundary_threshold if args.boundary_threshold is not None else 0.5

        config = ChunkerConfig(
            min_tokens=args.min_tokens,
            max_tokens=args.max_tokens,
            overlap_tokens=args.overlap_tokens,
            boundary_threshold=threshold,
            include_heading_context=not args.no_heading_context,
            tokenizer_name=args.tokenizer,
        )
        chunker = PorulChunker(config=config, detector=onnx_detector)
        chunks = chunker.chunk_file(args.file)
    except (PorulChunkerError, ValidationError, OSError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    if args.as_json:
        rendered = json.dumps(
            [chunk.model_dump(mode="json") for chunk in chunks],
            indent=2,
            ensure_ascii=False,
        )
    else:
        lines: list[str] = []
        for idx, chunk in enumerate(chunks):
            section = " / ".join(chunk.metadata.heading_path) or "(root)"
            lines.append(
                f"[{idx}] {chunk.chunk_id} | type={chunk.chunk_type} "
                f"| tokens={chunk.token_count} | section={section}"
            )
            lines.append(chunk.raw_content)
            lines.append("-" * 60)
        rendered = "\n".join(lines)

    if args.output is not None:
        args.output.write_text(rendered + "\n", encoding="utf-8")
    else:
        print(rendered)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
