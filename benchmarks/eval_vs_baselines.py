"""Head-to-head benchmark comparing Porul ONNX INT8/FP32 against FixedSize & Heuristic baselines."""

from __future__ import annotations

import argparse
import bisect
import ctypes
import json
import subprocess
import sys
import time
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import tiktoken

_REPO_ROOT = str(Path(__file__).resolve().parents[1])
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from training.windowing import compute_boundary_metrics  # noqa: E402

from porul_chunker.adapters.detectors import (  # noqa: E402
    HeuristicBoundaryDetector,
    OnnxBoundaryDetector,
)
from porul_chunker.adapters.parsers._base import HeadingTracker  # noqa: E402
from porul_chunker.adapters.tokenizers import TiktokenTokenizer  # noqa: E402
from porul_chunker.core.config import ChunkerConfig  # noqa: E402
from porul_chunker.core.models import Block, BlockType, DocumentIR, PorulChunk  # noqa: E402
from porul_chunker.pipeline.chunk_assembler import ChunkAssembler  # noqa: E402

_BLOCK_TYPE_MAP: dict[str, BlockType] = {member.value: member for member in BlockType}

STRATEGY_ORDER: tuple[str, ...] = (
    "fixed_512",
    "heuristic",
    "porul_int8",
    "porul_fp32",
)


@dataclass(frozen=True)
class EvalUnit:
    """One test.jsonl unit with ground-truth label and heading-drop flag."""

    doc_id: str
    unit_index: int
    text: str
    block_type: str
    heading_path: tuple[str, ...]
    heading_level: int | None
    language: str | None
    label: int
    heading_dropped_before: bool


def load_eval_docs(jsonl_path: Path) -> list[list[EvalUnit]]:
    """Load test.jsonl grouped by ``doc_id`` and ordered by ``unit_index``."""
    if not jsonl_path.is_file():
        raise FileNotFoundError(f"Test dataset not found: {jsonl_path}")

    docs: dict[str, list[EvalUnit]] = {}
    with jsonl_path.open("r", encoding="utf-8") as handle:
        for line in handle:
            stripped = line.strip()
            if not stripped:
                continue
            row = json.loads(stripped)
            unit = EvalUnit(
                doc_id=str(row["doc_id"]),
                unit_index=int(row["unit_index"]),
                text=str(row["text"]),
                block_type=str(row["block_type"]),
                heading_path=tuple(str(h) for h in row.get("heading_path", [])),
                heading_level=(
                    int(row["heading_level"]) if row.get("heading_level") is not None else None
                ),
                language=str(row["language"]) if row.get("language") is not None else None,
                label=int(row["label"]),
                heading_dropped_before=bool(row.get("heading_dropped_before", False)),
            )
            docs.setdefault(unit.doc_id, []).append(unit)

    return [sorted(units, key=lambda u: u.unit_index) for units in docs.values()]


def _units_to_doc_ir(units: Sequence[EvalUnit]) -> DocumentIR:
    """Reconstruct DocumentIR from surviving units without leaking dropped heading paths."""
    doc_id = units[0].doc_id
    tracker = HeadingTracker()
    blocks: list[Block] = []
    for u in units:
        if u.block_type == BlockType.HEADING.value:
            tracker.update(u.heading_level or 1, u.text)
        blocks.append(
            Block(
                block_id=f"{doc_id}::blk-{u.unit_index:04d}",
                block_type=_BLOCK_TYPE_MAP.get(u.block_type, BlockType.PARAGRAPH),
                content=u.text,
                level=u.heading_level,
                heading_path=tracker.current_path,
                language=u.language,
            )
        )
    return DocumentIR(doc_id=doc_id, source=doc_id, format="markdown", blocks=tuple(blocks))


def get_peak_rss_mb() -> float:
    """Return peak process working set / RSS in megabytes."""
    if sys.platform == "win32":
        from ctypes import wintypes

        class _ProcessMemoryCounters(ctypes.Structure):
            _fields_ = [
                ("cb", wintypes.DWORD),
                ("PageFaultCount", wintypes.DWORD),
                ("PeakWorkingSetSize", ctypes.c_size_t),
                ("WorkingSetSize", ctypes.c_size_t),
                ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                ("PagefileUsage", ctypes.c_size_t),
                ("PeakPagefileUsage", ctypes.c_size_t),
            ]

        counters = _ProcessMemoryCounters()
        counters.cb = ctypes.sizeof(_ProcessMemoryCounters)
        windll = getattr(ctypes, "windll", None)
        if windll is not None:
            get_current_process = windll.kernel32.GetCurrentProcess
            get_current_process.restype = wintypes.HANDLE
            get_process_memory_info = windll.psapi.GetProcessMemoryInfo
            get_process_memory_info.argtypes = [
                wintypes.HANDLE,
                ctypes.POINTER(_ProcessMemoryCounters),
                wintypes.DWORD,
            ]
            get_process_memory_info.restype = wintypes.BOOL
            handle = get_current_process()
            if get_process_memory_info(handle, ctypes.byref(counters), counters.cb):
                return float(counters.PeakWorkingSetSize) / (1024.0 * 1024.0)
        return 0.0

    import resource

    usage = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    divisor = (1024.0 * 1024.0) if sys.platform == "darwin" else 1024.0
    return float(usage) / divisor


def _check_table_preserved(table_text: str, chunks: Sequence[PorulChunk]) -> bool:
    """Verify a Markdown table is intact or row-split with repeated headers."""
    if any(table_text in chunk.raw_content for chunk in chunks):
        return True

    lines = [ln for ln in table_text.splitlines() if ln.strip()]
    if len(lines) < 3:
        return False

    header = lines[0]
    separator = lines[1]
    expected_rows = lines[2:]
    collected_rows: list[str] = []

    for chunk in chunks:
        if not chunk.metadata.has_table:
            continue
        chunk_lines = chunk.raw_content.splitlines()
        if len(chunk_lines) >= 3 and chunk_lines[0] == header and chunk_lines[1] == separator:
            collected_rows.extend(chunk_lines[2:])

    n = len(expected_rows)
    if n == 0 or len(collected_rows) < n:
        return False
    return any(
        collected_rows[i : i + n] == expected_rows
        for i in range(len(collected_rows) - n + 1)
    )


def _count_intact_code_and_tables(
    units: Sequence[EvalUnit],
    chunks: Sequence[PorulChunk],
) -> tuple[int, int]:
    total = 0
    intact = 0
    for unit in units:
        if unit.block_type == BlockType.CODE.value:
            total += 1
            if any(unit.text in chunk.raw_content for chunk in chunks):
                intact += 1
        elif unit.block_type == BlockType.TABLE.value:
            total += 1
            if _check_table_preserved(unit.text, chunks):
                intact += 1
    return intact, total


def _eval_fixed_512(
    docs: Sequence[Sequence[EvalUnit]],
    tokenizer: TiktokenTokenizer,
) -> dict[str, Any]:
    encoding = tiktoken.get_encoding(tokenizer.encoding_name)
    y_true: list[int] = []
    y_pred: list[int] = []
    dropped_true_indices: list[int] = []

    total_tokens = 0
    intact_blocks = 0
    total_code_table = 0

    t0 = time.perf_counter()
    for units in docs:
        pieces: list[str] = []
        byte_starts: list[int] = []
        cursor = 0
        for idx, unit in enumerate(units):
            if idx > 0:
                cursor += 2  # "\n\n"
            pieces.append(unit.text)
            byte_starts.append(cursor)
            cursor += len(unit.text.encode("utf-8"))

        full_text = "\n\n".join(pieces)
        token_ids = encoding.encode(full_text, disallowed_special=())
        total_tokens += len(token_ids)

        cum_bytes: list[int] = []
        running = 0
        for tid in token_ids:
            running += len(encoding.decode_single_token_bytes(tid))
            cum_bytes.append(running)

        unit_chunk_idx: list[int] = []
        for b_start in byte_starts:
            tok_pos = bisect.bisect_right(cum_bytes, b_start)
            if tok_pos >= len(token_ids):
                tok_pos = max(0, len(token_ids) - 1)
            unit_chunk_idx.append(tok_pos // 512)

        for idx, unit in enumerate(units):
            truth = 0 if idx == 0 else unit.label
            pred = 1 if (idx > 0 and unit_chunk_idx[idx] != unit_chunk_idx[idx - 1]) else 0
            if unit.heading_dropped_before and truth == 1:
                dropped_true_indices.append(len(y_true))
            y_true.append(truth)
            y_pred.append(pred)

        fixed_chunks = tokenizer.split_by_tokens(full_text, max_tokens=512, overlap_tokens=0)
        for unit in units:
            if unit.block_type in {BlockType.CODE.value, BlockType.TABLE.value}:
                total_code_table += 1
                if any(unit.text in chunk_text for chunk_text in fixed_chunks):
                    intact_blocks += 1

    elapsed_s = time.perf_counter() - t0
    return _build_result_payload(
        strategy="fixed_512",
        display_name="FixedSize (512 tokens)",
        y_true=y_true,
        y_probs=[float(p) for p in y_pred],
        threshold=0.5,
        dropped_true_indices=dropped_true_indices,
        intact_blocks=intact_blocks,
        total_code_table=total_code_table,
        num_docs=len(docs),
        total_tokens=total_tokens,
        elapsed_s=elapsed_s,
        load_ms=0.0,
        model_size_mb=0.0,
    )


def _eval_porul_pipeline(
    *,
    strategy: str,
    display_name: str,
    docs: Sequence[Sequence[EvalUnit]],
    tokenizer: TiktokenTokenizer,
    detector: HeuristicBoundaryDetector | OnnxBoundaryDetector,
    threshold: float,
    load_ms: float,
    model_size_mb: float,
) -> dict[str, Any]:
    config = ChunkerConfig(
        min_tokens=64,
        max_tokens=512,
        boundary_threshold=threshold,
    )
    assembler = ChunkAssembler(config=config, detector=detector, tokenizer=tokenizer)

    doc_irs = [_units_to_doc_ir(units) for units in docs]
    total_tokens = sum(
        tokenizer.count_tokens(unit.text)
        for units in docs
        for unit in units
    )

    y_true: list[int] = []
    y_probs: list[float] = []
    dropped_true_indices: list[int] = []
    intact_blocks = 0
    total_code_table = 0

    t0 = time.perf_counter()
    for units, doc_ir in zip(docs, doc_irs, strict=True):
        probs = detector.predict_boundaries(doc_ir.blocks)
        chunks = assembler.assemble(doc_ir)

        for idx, unit in enumerate(units):
            truth = 0 if idx == 0 else unit.label
            if unit.heading_dropped_before and truth == 1:
                dropped_true_indices.append(len(y_true))
            y_true.append(truth)
            y_probs.append(0.0 if idx == 0 else float(probs[idx]))

        doc_intact, doc_total = _count_intact_code_and_tables(units, chunks)
        intact_blocks += doc_intact
        total_code_table += doc_total

    elapsed_s = time.perf_counter() - t0
    return _build_result_payload(
        strategy=strategy,
        display_name=display_name,
        y_true=y_true,
        y_probs=y_probs,
        threshold=threshold,
        dropped_true_indices=dropped_true_indices,
        intact_blocks=intact_blocks,
        total_code_table=total_code_table,
        num_docs=len(docs),
        total_tokens=total_tokens,
        elapsed_s=elapsed_s,
        load_ms=load_ms,
        model_size_mb=model_size_mb,
    )


def _build_result_payload(
    *,
    strategy: str,
    display_name: str,
    y_true: Sequence[int],
    y_probs: Sequence[float],
    threshold: float,
    dropped_true_indices: Sequence[int],
    intact_blocks: int,
    total_code_table: int,
    num_docs: int,
    total_tokens: int,
    elapsed_s: float,
    load_ms: float,
    model_size_mb: float,
) -> dict[str, Any]:
    overall = compute_boundary_metrics(y_true, y_probs, threshold=threshold)
    dropped_hits = sum(
        1 for idx in dropped_true_indices if y_probs[idx] >= threshold
    )
    dropped_total = len(dropped_true_indices)
    heading_dropped_recall = (dropped_hits / dropped_total) if dropped_total > 0 else 0.0
    integrity_pct = (intact_blocks / total_code_table * 100.0) if total_code_table > 0 else 100.0

    ms_per_doc = (elapsed_s * 1000.0) / max(1, num_docs)
    tokens_per_sec = total_tokens / max(1e-6, elapsed_s)
    peak_ram_mb = get_peak_rss_mb()

    return {
        "strategy": strategy,
        "display_name": display_name,
        "threshold": threshold,
        "boundary_f1": round(overall.f1, 4),
        "precision": round(overall.precision, 4),
        "recall": round(overall.recall, 4),
        "heading_dropped_recall": round(heading_dropped_recall, 4),
        "heading_dropped_hits": dropped_hits,
        "heading_dropped_total": dropped_total,
        "code_table_integrity_pct": round(integrity_pct, 2),
        "intact_code_table_blocks": intact_blocks,
        "total_code_table_blocks": total_code_table,
        "ms_per_doc": round(ms_per_doc, 2),
        "tokens_per_sec": round(tokens_per_sec, 1),
        "load_ms": round(load_ms, 2),
        "model_size_mb": round(model_size_mb, 2),
        "peak_ram_mb": round(peak_ram_mb, 2),
        "counts": {
            "tp": overall.tp,
            "fp": overall.fp,
            "fn": overall.fn,
            "tn": overall.tn,
        },
    }


def run_single_strategy(
    *,
    strategy: str,
    test_jsonl: Path,
    model_dir: Path,
    threads: int,
) -> dict[str, Any]:
    """Run one benchmark strategy in-process (used directly or via isolated subprocess)."""
    docs = load_eval_docs(test_jsonl)
    tokenizer = TiktokenTokenizer("cl100k_base")

    if strategy == "fixed_512":
        return _eval_fixed_512(docs, tokenizer)

    if strategy == "heuristic":
        detector = HeuristicBoundaryDetector()
        return _eval_porul_pipeline(
            strategy="heuristic",
            display_name="Heuristic (Headings-only)",
            docs=docs,
            tokenizer=tokenizer,
            detector=detector,
            threshold=0.5,
            load_ms=0.0,
            model_size_mb=0.0,
        )

    if strategy in {"porul_int8", "porul_fp32"}:
        quantized = strategy == "porul_int8"
        onnx_det = OnnxBoundaryDetector(
            model_path=model_dir,
            quantized=quantized,
            intra_op_num_threads=threads,
            max_batch_size=4,
            use_structural_headings=True,
        )
        t_load = time.perf_counter()
        onnx_det.load()
        load_ms = (time.perf_counter() - t_load) * 1000.0
        # Warm up session once before timing the 126-doc sweep.
        if docs:
            _ = onnx_det.predict_boundaries(_units_to_doc_ir(docs[0]).blocks)

        model_file = model_dir / ("model_int8.onnx" if quantized else "model.onnx")
        model_size_mb = model_file.stat().st_size / (1024.0 * 1024.0)
        display_name = "Porul Hybrid INT8" if quantized else "Porul Hybrid FP32"
        return _eval_porul_pipeline(
            strategy=strategy,
            display_name=display_name,
            docs=docs,
            tokenizer=tokenizer,
            detector=onnx_det,
            threshold=onnx_det.optimal_threshold,
            load_ms=load_ms,
            model_size_mb=model_size_mb,
        )

    raise ValueError(f"Unknown strategy {strategy!r}. Expected one of {STRATEGY_ORDER}.")


def format_markdown_table(results: Sequence[dict[str, Any]]) -> str:
    """Format benchmark results as a GitHub/HF-ready Markdown comparison table."""
    lines = [
        "| Strategy | Boundary F1 | Precision | Recall | Heading-Dropped Recall | "
        "Code & Table Integrity | CPU Latency (ms/doc) | Throughput (tok/s) | "
        "Model Size (MB) | Peak RAM (MB) |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for r in results:
        lines.append(
            f"| {r['display_name']} | {r['boundary_f1']:.4f} | {r['precision']:.4f} | "
            f"{r['recall']:.4f} | {r['heading_dropped_recall']:.4f} | "
            f"{r['code_table_integrity_pct']:.1f}% | {r['ms_per_doc']:.2f} | "
            f"{r['tokens_per_sec']:.1f} | {r['model_size_mb']:.2f} | {r['peak_ram_mb']:.1f} |"
        )
    return "\n".join(lines)


def build_arg_parser() -> argparse.ArgumentParser:
    """Construct CLI parser for head-to-head baseline benchmarking."""
    parser = argparse.ArgumentParser(
        description="Benchmark Porul ONNX INT8/FP32 vs FixedSize and Heuristic baselines."
    )
    parser.add_argument(
        "--test-jsonl",
        type=Path,
        default=Path("data/processed/test.jsonl"),
        help="Path to test.jsonl (default: data/processed/test.jsonl).",
    )
    parser.add_argument(
        "--model-dir",
        type=Path,
        default=Path("models/porul-v0.1"),
        help="Path to ONNX model bundle directory (default: models/porul-v0.1).",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("benchmarks/results_v0.1.json"),
        help="Output JSON path (default: benchmarks/results_v0.1.json).",
    )
    parser.add_argument(
        "--threads",
        type=int,
        default=2,
        help="ONNX Runtime intra_op_num_threads (default: 2).",
    )
    parser.add_argument(
        "--only",
        type=str,
        default=None,
        choices=STRATEGY_ORDER,
        help="Internal/single-strategy mode emitting raw JSON for one strategy.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint running isolated per-strategy benchmarks and writing results JSON."""
    args = build_arg_parser().parse_args(list(argv) if argv is not None else None)

    if args.only is not None:
        result = run_single_strategy(
            strategy=args.only,
            test_jsonl=args.test_jsonl,
            model_dir=args.model_dir,
            threads=args.threads,
        )
        print(json.dumps(result))
        return 0

    results: list[dict[str, Any]] = []
    for strategy in STRATEGY_ORDER:
        cmd = [
            sys.executable,
            str(Path(__file__).resolve()),
            "--test-jsonl",
            str(args.test_jsonl),
            "--model-dir",
            str(args.model_dir),
            "--threads",
            str(args.threads),
            "--only",
            strategy,
        ]
        proc = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            encoding="utf-8",
            check=True,
        )
        results.append(json.loads(proc.stdout.strip()))

    docs = load_eval_docs(args.test_jsonl)
    payload: dict[str, Any] = {
        "dataset": str(args.test_jsonl),
        "num_docs": len(docs),
        "num_units": sum(len(d) for d in docs),
        "threads": args.threads,
        "results": results,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")

    print(format_markdown_table(results))
    return 0


if __name__ == "__main__":
    sys.exit(main())
