"""Export trained boundary classifier to FP32 & INT8 ONNX and benchmark parity/latency."""

from __future__ import annotations

import argparse
import importlib
import inspect
import json
import shutil
import sys
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

_REPO_ROOT = str(Path(__file__).resolve().parents[1])
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from training.windowing import (  # noqa: E402
    DEFAULT_LEFT_CONTEXT_UNITS,
    DEFAULT_MAX_SEQ_LEN,
    DEFAULT_MAX_UNIT_TOKENS,
    DEFAULT_RIGHT_CONTEXT_UNITS,
    PackedWindow,
    UnitSample,
    compute_boundary_metrics,
    load_grouped_jsonl,
    pack_document_windows,
    reconstruct_unit_probabilities,
)

TOKENIZER_FILENAMES: tuple[str, ...] = (
    "tokenizer.json",
    "vocab.txt",
    "tokenizer_config.json",
    "special_tokens_map.json",
)


def _resolve_config_path(model_dir: Path, config_path: Path | None) -> Path:
    """Resolve ``porul_config.json`` from explicit path, ``model_dir``, or its parent."""
    if config_path is not None:
        if not config_path.is_file():
            raise FileNotFoundError(f"Config file not found: {config_path}")
        return config_path

    for candidate in (model_dir / "porul_config.json", model_dir.parent / "porul_config.json"):
        if candidate.is_file():
            return candidate
    raise FileNotFoundError(
        f"Could not locate porul_config.json in {model_dir} or {model_dir.parent}."
    )


def _evaluate_onnx_session(
    ort_session: Any,
    docs: Sequence[Sequence[UnitSample]],
    doc_windows: Sequence[Sequence[PackedWindow]],
    *,
    threshold: float,
    np_mod: Any,
) -> tuple[dict[str, Any], float]:
    """Run CPU ONNX inference over all docs and return metrics + latency (ms/doc)."""
    input_names = {inp.name for inp in ort_session.get_inputs()}
    y_true: list[int] = []
    y_probs: list[float] = []

    start_time = time.perf_counter()
    for units, windows in zip(docs, doc_windows, strict=True):
        doc_logits: list[list[list[float]]] = []
        for window in windows:
            feed: dict[str, Any] = {
                "input_ids": np_mod.asarray([window.input_ids], dtype=np_mod.int64),
                "attention_mask": np_mod.asarray([window.attention_mask], dtype=np_mod.int64),
            }
            if "token_type_ids" in input_names:
                feed["token_type_ids"] = np_mod.zeros(
                    (1, len(window.input_ids)),
                    dtype=np_mod.int64,
                )
            outputs = ort_session.run(None, feed)
            logits_arr = outputs[0][0].tolist()
            doc_logits.append(logits_arr)

        probs = reconstruct_unit_probabilities(len(units), windows, doc_logits)
        y_true.extend(0 if idx == 0 else unit.label for idx, unit in enumerate(units))
        y_probs.extend(probs)

    elapsed_ms = (time.perf_counter() - start_time) * 1000.0
    ms_per_doc = elapsed_ms / max(1, len(docs))
    metrics = compute_boundary_metrics(y_true, y_probs, threshold=threshold)
    return metrics.to_dict(), ms_per_doc


def export_and_benchmark(
    *,
    model_dir: Path,
    export_dir: Path,
    test_jsonl: Path,
    config_path: Path | None = None,
    opset: int = 17,
) -> dict[str, Any]:
    """Export FP32 ONNX, quantize to INT8, copy bundle files, and verify on ``test_jsonl``."""
    np_mod = importlib.import_module("numpy")
    torch_mod = importlib.import_module("torch")
    transformers_mod = importlib.import_module("transformers")
    ort_mod = importlib.import_module("onnxruntime")
    ort_quant = importlib.import_module("onnxruntime.quantization")

    resolved_config_path = _resolve_config_path(model_dir, config_path)
    porul_config: dict[str, Any] = json.loads(
        resolved_config_path.read_text(encoding="utf-8")
    )

    export_dir.mkdir(parents=True, exist_ok=True)
    fp32_path = export_dir / "model.onnx"
    int8_path = export_dir / "model_int8.onnx"

    tokenizer = transformers_mod.AutoTokenizer.from_pretrained(model_dir)
    model = transformers_mod.AutoModelForTokenClassification.from_pretrained(model_dir)
    model.eval()
    model.to("cpu")

    seq_len = 16
    dummy_input_ids = torch_mod.ones((1, seq_len), dtype=torch_mod.long)
    dummy_attention_mask = torch_mod.ones((1, seq_len), dtype=torch_mod.long)

    forward_params = inspect.signature(model.forward).parameters
    model_inputs = set(getattr(tokenizer, "model_input_names", ()))
    use_token_type_ids = "token_type_ids" in model_inputs and "token_type_ids" in forward_params

    input_names = ["input_ids", "attention_mask"]
    dynamic_axes: dict[str, dict[int, str]] = {
        "input_ids": {0: "batch_size", 1: "sequence_length"},
        "attention_mask": {0: "batch_size", 1: "sequence_length"},
        "logits": {0: "batch_size", 1: "sequence_length"},
    }
    dummy_inputs: tuple[Any, ...]
    if use_token_type_ids:
        dummy_token_type_ids = torch_mod.zeros((1, seq_len), dtype=torch_mod.long)
        dummy_inputs = (dummy_input_ids, dummy_attention_mask, dummy_token_type_ids)
        input_names.append("token_type_ids")
        dynamic_axes["token_type_ids"] = {0: "batch_size", 1: "sequence_length"}
    else:
        dummy_inputs = (dummy_input_ids, dummy_attention_mask)

    export_kwargs: dict[str, Any] = {
        "export_params": True,
        "opset_version": opset,
        "do_constant_folding": True,
        "input_names": input_names,
        "output_names": ["logits"],
        "dynamic_axes": dynamic_axes,
    }
    if "dynamo" in inspect.signature(torch_mod.onnx.export).parameters:
        export_kwargs["dynamo"] = False

    torch_mod.onnx.export(model, dummy_inputs, str(fp32_path), **export_kwargs)

    ort_quant.quantize_dynamic(
        model_input=str(fp32_path),
        model_output=str(int8_path),
        weight_type=ort_quant.QuantType.QInt8,
    )

    copied_files: list[str] = []
    for filename in TOKENIZER_FILENAMES:
        src_file = model_dir / filename
        if src_file.is_file():
            shutil.copy2(src_file, export_dir / filename)
            copied_files.append(filename)

    export_config = dict(porul_config)
    export_config["onnx_fp32_filename"] = fp32_path.name
    export_config["onnx_int8_filename"] = int8_path.name
    (export_dir / "porul_config.json").write_text(
        json.dumps(export_config, indent=2),
        encoding="utf-8",
    )

    test_docs = load_grouped_jsonl(test_jsonl)
    max_seq_len = int(porul_config.get("max_seq_len", DEFAULT_MAX_SEQ_LEN))
    max_unit_tokens = int(porul_config.get("max_unit_tokens", DEFAULT_MAX_UNIT_TOKENS))
    left_ctx = int(porul_config.get("left_context_units", DEFAULT_LEFT_CONTEXT_UNITS))
    right_ctx = int(porul_config.get("right_context_units", DEFAULT_RIGHT_CONTEXT_UNITS))
    threshold = float(porul_config.get("optimal_threshold", 0.5))

    cls_id = int(tokenizer.cls_token_id if tokenizer.cls_token_id is not None else 101)
    sep_id = int(tokenizer.sep_token_id if tokenizer.sep_token_id is not None else 102)
    unk_id = int(tokenizer.unk_token_id if tokenizer.unk_token_id is not None else 0)

    def _tokenize(text: str) -> list[int]:
        return [int(x) for x in tokenizer.encode(text, add_special_tokens=False)]

    doc_windows = [
        pack_document_windows(
            units,
            _tokenize,
            max_seq_len=max_seq_len,
            left_context_units=left_ctx,
            right_context_units=right_ctx,
            max_unit_tokens=max_unit_tokens,
            cls_token_id=cls_id,
            sep_token_id=sep_id,
            unk_token_id=unk_id,
        )
        for units in test_docs
    ]

    fp32_session = ort_mod.InferenceSession(str(fp32_path), providers=["CPUExecutionProvider"])
    int8_session = ort_mod.InferenceSession(str(int8_path), providers=["CPUExecutionProvider"])

    fp32_metrics, fp32_ms = _evaluate_onnx_session(
        fp32_session,
        test_docs,
        doc_windows,
        threshold=threshold,
        np_mod=np_mod,
    )
    int8_metrics, int8_ms = _evaluate_onnx_session(
        int8_session,
        test_docs,
        doc_windows,
        threshold=threshold,
        np_mod=np_mod,
    )

    fp32_size_mb = fp32_path.stat().st_size / (1024.0 * 1024.0)
    int8_size_mb = int8_path.stat().st_size / (1024.0 * 1024.0)

    report: dict[str, Any] = {
        "opset": opset,
        "num_test_docs": len(test_docs),
        "threshold": threshold,
        "copied_tokenizer_files": copied_files,
        "fp32": {
            "path": str(fp32_path),
            "size_mb": round(fp32_size_mb, 3),
            "cpu_ms_per_doc": round(fp32_ms, 3),
            "metrics": fp32_metrics,
        },
        "int8": {
            "path": str(int8_path),
            "size_mb": round(int8_size_mb, 3),
            "cpu_ms_per_doc": round(int8_ms, 3),
            "metrics": int8_metrics,
        },
        "parity": {
            "f1_diff": round(abs(fp32_metrics["f1"] - int8_metrics["f1"]), 6),
            "size_reduction_ratio": round(fp32_size_mb / max(1e-6, int8_size_mb), 3),
            "cpu_speedup": round(fp32_ms / max(1e-6, int8_ms), 3),
        },
    }

    (export_dir / "onnx_export_report.json").write_text(
        json.dumps(report, indent=2),
        encoding="utf-8",
    )
    print(json.dumps(report, indent=2))
    return report


def build_arg_parser() -> argparse.ArgumentParser:
    """Construct the CLI argument parser for ``export_onnx.py``."""
    parser = argparse.ArgumentParser(
        description="Export trained model to FP32 & INT8 ONNX and benchmark on test.jsonl."
    )
    parser.add_argument(
        "--model-dir",
        type=Path,
        default=Path("artifacts/boundary_model/best_model"),
        help="Path to the saved Hugging Face model directory.",
    )
    parser.add_argument(
        "--export-dir",
        type=Path,
        default=Path("artifacts/boundary_onnx"),
        help="Target directory for ONNX models, tokenizer files, and report.",
    )
    parser.add_argument(
        "--test-jsonl",
        type=Path,
        default=Path("data/processed/test.jsonl"),
        help="Path to test.jsonl used for parity and latency verification.",
    )
    parser.add_argument(
        "--config-path",
        type=Path,
        default=None,
        help="Optional explicit path to porul_config.json.",
    )
    parser.add_argument("--opset", type=int, default=17, help="ONNX opset version (default: 17).")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint for ONNX export and quantization benchmark."""
    args = build_arg_parser().parse_args(list(argv) if argv is not None else None)
    export_and_benchmark(
        model_dir=args.model_dir,
        export_dir=args.export_dir,
        test_jsonl=args.test_jsonl,
        config_path=args.config_path,
        opset=args.opset,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
