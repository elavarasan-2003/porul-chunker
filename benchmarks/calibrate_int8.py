"""Calibrate INT8 threshold for OnnxBoundaryDetector on val.jsonl and verify test.jsonl."""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

_REPO_ROOT = str(Path(__file__).resolve().parents[1])
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from training.windowing import (  # noqa: E402
    UnitSample,
    compute_boundary_metrics,
    find_best_threshold,
    load_grouped_jsonl,
)

from porul_chunker.adapters.detectors import OnnxBoundaryDetector  # noqa: E402
from porul_chunker.core.models import Block, BlockType  # noqa: E402

_BLOCK_TYPE_MAP: dict[str, BlockType] = {member.value: member for member in BlockType}


def _units_to_blocks(units: Sequence[UnitSample]) -> list[Block]:
    blocks: list[Block] = []
    for unit in units:
        btype = _BLOCK_TYPE_MAP.get(unit.block_type, BlockType.PARAGRAPH)
        blocks.append(
            Block(
                block_id=f"{unit.doc_id}:{unit.unit_index}",
                block_type=btype,
                content=unit.text,
            )
        )
    return blocks


def _evaluate_split(
    detector: OnnxBoundaryDetector,
    docs: Sequence[Sequence[UnitSample]],
) -> tuple[list[int], list[float], float]:
    y_true: list[int] = []
    y_probs: list[float] = []
    t0 = time.perf_counter()
    for units in docs:
        blocks = _units_to_blocks(units)
        probs = detector.predict_boundaries(blocks)
        y_true.extend(0 if idx == 0 else unit.label for idx, unit in enumerate(units))
        y_probs.extend(probs)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    ms_per_doc = elapsed_ms / max(1, len(docs))
    return y_true, y_probs, ms_per_doc


def calibrate_int8(
    *,
    model_dir: Path,
    data_dir: Path,
    intra_op_num_threads: int = 1,
    write_config: bool = True,
) -> dict[str, Any]:
    """Sweep INT8 threshold on val.jsonl, evaluate test.jsonl, and update porul_config.json."""
    val_docs = load_grouped_jsonl(data_dir / "val.jsonl")
    test_docs = load_grouped_jsonl(data_dir / "test.jsonl")

    detector = OnnxBoundaryDetector(
        model_path=model_dir,
        quantized=True,
        intra_op_num_threads=intra_op_num_threads,
    )
    detector.load()

    val_true, val_probs, val_ms_per_doc = _evaluate_split(detector, val_docs)
    best_threshold_int8, val_best = find_best_threshold(val_true, val_probs)

    test_true, test_probs, test_ms_per_doc = _evaluate_split(detector, test_docs)
    test_calibrated = compute_boundary_metrics(
        test_true,
        test_probs,
        threshold=best_threshold_int8,
    )

    config_path = model_dir / "porul_config.json"
    config = json.loads(config_path.read_text(encoding="utf-8"))
    fp32_threshold = float(config.get("optimal_threshold", 0.5))
    test_at_fp32_thresh = compute_boundary_metrics(
        test_true,
        test_probs,
        threshold=fp32_threshold,
    )

    if write_config:
        config["optimal_threshold_int8"] = best_threshold_int8
        config_path.write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")

    report: dict[str, Any] = {
        "model_dir": str(model_dir),
        "intra_op_num_threads": intra_op_num_threads,
        "fp32_threshold": fp32_threshold,
        "optimal_threshold_int8": best_threshold_int8,
        "val": val_best.to_dict(),
        "test_calibrated": test_calibrated.to_dict(),
        "test_at_fp32_threshold": test_at_fp32_thresh.to_dict(),
        "latency": {
            "val_ms_per_doc": round(val_ms_per_doc, 2),
            "test_ms_per_doc": round(test_ms_per_doc, 2),
        },
    }
    return report


def build_arg_parser() -> argparse.ArgumentParser:
    """Construct CLI parser for INT8 threshold calibration."""
    parser = argparse.ArgumentParser(description="Calibrate INT8 boundary threshold on val.jsonl.")
    parser.add_argument(
        "--model-dir",
        type=Path,
        default=Path("models/porul-v0.1"),
        help="Path to ONNX model bundle directory.",
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=Path("data/processed"),
        help="Path to directory containing val.jsonl and test.jsonl.",
    )
    parser.add_argument(
        "--threads",
        type=int,
        default=1,
        help="ONNX Runtime intra_op_num_threads (default: 1).",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Evaluate without modifying porul_config.json.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint for INT8 calibration."""
    args = build_arg_parser().parse_args(list(argv) if argv is not None else None)
    report = calibrate_int8(
        model_dir=args.model_dir,
        data_dir=args.data_dir,
        intra_op_num_threads=args.threads,
        write_config=not args.dry_run,
    )
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
