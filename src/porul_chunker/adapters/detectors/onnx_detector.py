"""ONNX Runtime + Hugging Face Hub implementation of ``BoundaryDetectorPort``."""

from __future__ import annotations

import importlib
import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from porul_chunker.adapters.detectors._windowing import (
    DEFAULT_CLS_TOKEN_ID,
    DEFAULT_LEFT_CONTEXT_UNITS,
    DEFAULT_MAX_SEQ_LEN,
    DEFAULT_MAX_UNIT_TOKENS,
    DEFAULT_PAD_TOKEN_ID,
    DEFAULT_RIGHT_CONTEXT_UNITS,
    DEFAULT_SEP_TOKEN_ID,
    DEFAULT_UNK_TOKEN_ID,
    pack_inference_windows,
    pad_window_batch,
    reconstruct_unit_probabilities,
)
from porul_chunker.core.exceptions import BoundaryDetectionError
from porul_chunker.core.models import Block, BlockType

DEFAULT_HF_REPO_ID = "elavarasant/porul-chunker-v0.1"


class OnnxBoundaryDetector:
    """CPU-first ONNX Runtime ``BoundaryDetectorPort`` for semantic boundary prediction.

    Optional dependencies (``onnxruntime``, ``tokenizers``, ``huggingface-hub``) are
    imported lazily inside :meth:`load` so environments without ``[onnx]`` extras can
    still import the package without pulling in ML runtimes.
    """

    def __init__(
        self,
        model_id_or_path: str | Path | None = None,
        *,
        model_path: str | Path | None = None,
        repo_id: str | None = None,
        quantized: bool = True,
        model_filename: str | None = None,
        tokenizer_filename: str = "tokenizer.json",
        config_filename: str = "porul_config.json",
        revision: str | None = None,
        cache_dir: Path | None = None,
        providers: Sequence[str] | None = None,
        max_length: int | None = None,
        intra_op_num_threads: int = 2,
        inter_op_num_threads: int = 1,
        max_batch_size: int = 4,
        batch_size: int | None = None,
        use_structural_headings: bool = True,
    ) -> None:
        if model_path is not None and repo_id is not None:
            raise BoundaryDetectionError(
                "Specify either 'model_path' or 'repo_id', not both."
            )
        if max_length is not None and max_length <= 0:
            raise BoundaryDetectionError(f"max_length must be positive, got {max_length}.")
        if intra_op_num_threads < 0:
            raise BoundaryDetectionError(
                f"intra_op_num_threads must be >= 0, got {intra_op_num_threads}."
            )
        if inter_op_num_threads < 0:
            raise BoundaryDetectionError(
                f"inter_op_num_threads must be >= 0, got {inter_op_num_threads}."
            )
        effective_batch_size = batch_size if batch_size is not None else max_batch_size
        if effective_batch_size <= 0:
            raise BoundaryDetectionError(
                f"max_batch_size must be positive, got {effective_batch_size}."
            )

        self._force_local = False
        self._force_hub = False
        if model_path is not None:
            resolved_target: str | Path = Path(model_path)
            self._force_local = True
        elif repo_id is not None:
            resolved_target = repo_id
            self._force_hub = True
        elif model_id_or_path is not None:
            resolved_target = model_id_or_path
            self._force_local = isinstance(model_id_or_path, Path)
        else:
            resolved_target = DEFAULT_HF_REPO_ID
            self._force_hub = True

        self._model_id_or_path: str | Path = resolved_target
        self._quantized = quantized
        self._explicit_model_filename = model_filename
        self._model_filename = (
            model_filename
            if model_filename is not None
            else ("model_int8.onnx" if quantized else "model.onnx")
        )
        self._tokenizer_filename = tokenizer_filename
        self._config_filename = config_filename
        self._revision = revision
        self._cache_dir = Path(cache_dir) if cache_dir is not None else None
        self._providers = tuple(providers) if providers is not None else ("CPUExecutionProvider",)
        self._intra_op_num_threads = intra_op_num_threads
        self._inter_op_num_threads = inter_op_num_threads
        self._max_batch_size = effective_batch_size
        self._use_structural_headings = use_structural_headings

        self._max_length_override = max_length
        self._max_seq_len = max_length if max_length is not None else DEFAULT_MAX_SEQ_LEN
        self._max_unit_tokens = DEFAULT_MAX_UNIT_TOKENS
        self._left_context_units = DEFAULT_LEFT_CONTEXT_UNITS
        self._right_context_units = DEFAULT_RIGHT_CONTEXT_UNITS
        self._cls_token_id = DEFAULT_CLS_TOKEN_ID
        self._sep_token_id = DEFAULT_SEP_TOKEN_ID
        self._pad_token_id = DEFAULT_PAD_TOKEN_ID
        self._unk_token_id = DEFAULT_UNK_TOKEN_ID
        self._optimal_threshold_fp32 = 0.5
        self._optimal_threshold_int8: float | None = None
        self._porul_config: dict[str, Any] = {}

        self._session: Any = None
        self._tokenizer: Any = None
        self._numpy: Any = None

        self._try_load_local_config()

    @property
    def model_id_or_path(self) -> str | Path:
        """Configured local directory or Hugging Face Hub repository ID."""
        return self._model_id_or_path

    @property
    def quantized(self) -> bool:
        """Whether INT8 quantized ONNX weights (``model_int8.onnx``) are preferred."""
        return self._quantized

    @property
    def optimal_threshold(self) -> float:
        """Recommended boundary threshold from ``porul_config.json`` (default ``0.5``).

        Uses ``optimal_threshold_int8`` when ``quantized=True`` (falling back to
        ``optimal_threshold``), and ``optimal_threshold`` when ``quantized=False``.
        """
        if self._quantized and self._optimal_threshold_int8 is not None:
            return self._optimal_threshold_int8
        return self._optimal_threshold_fp32

    @property
    def intra_op_num_threads(self) -> int:
        """Configured ONNX Runtime intra-op thread count."""
        return self._intra_op_num_threads

    @property
    def inter_op_num_threads(self) -> int:
        """Configured ONNX Runtime inter-op thread count."""
        return self._inter_op_num_threads

    @property
    def max_batch_size(self) -> int:
        """Maximum number of windows processed per ONNX micro-batch."""
        return self._max_batch_size

    @property
    def use_structural_headings(self) -> bool:
        """Whether ``BlockType.HEADING`` blocks (at index > 0) receive ``1.0``."""
        return self._use_structural_headings

    @property
    def porul_config(self) -> dict[str, Any]:
        """Loaded ``porul_config.json`` dictionary (empty if no config was found)."""
        return dict(self._porul_config)

    @property
    def is_loaded(self) -> bool:
        """Return ``True`` when both ONNX session and tokenizer have been initialized."""
        return self._session is not None and self._tokenizer is not None

    def _try_load_local_config(self) -> None:
        if self._force_hub:
            return
        candidate = Path(self._model_id_or_path)
        config_dir = candidate.parent if candidate.is_file() else candidate
        for filename in (self._config_filename, "config.json"):
            config_path = config_dir / filename
            if config_path.is_file():
                self._apply_config_file(config_path)
                return

    def _apply_config_file(self, config_path: Path) -> None:
        try:
            raw = json.loads(config_path.read_text(encoding="utf-8"))
        except Exception as exc:
            raise BoundaryDetectionError(
                f"Failed to parse {config_path}: {exc}"
            ) from exc

        if not isinstance(raw, dict):
            raise BoundaryDetectionError(
                f"Invalid config format in {config_path}: expected JSON object."
            )

        self._porul_config = raw
        if "optimal_threshold" in raw:
            threshold = float(raw["optimal_threshold"])
            if not 0.0 <= threshold <= 1.0:
                raise BoundaryDetectionError(
                    f"Invalid optimal_threshold {threshold} in {config_path}."
                )
            self._optimal_threshold_fp32 = threshold

        if "optimal_threshold_int8" in raw:
            threshold_int8 = float(raw["optimal_threshold_int8"])
            if not 0.0 <= threshold_int8 <= 1.0:
                raise BoundaryDetectionError(
                    f"Invalid optimal_threshold_int8 {threshold_int8} in {config_path}."
                )
            self._optimal_threshold_int8 = threshold_int8

        if self._max_length_override is None and "max_seq_len" in raw:
            self._max_seq_len = int(raw["max_seq_len"])
        if "max_unit_tokens" in raw:
            self._max_unit_tokens = int(raw["max_unit_tokens"])
        if "left_context_units" in raw:
            self._left_context_units = int(raw["left_context_units"])
        if "right_context_units" in raw:
            self._right_context_units = int(raw["right_context_units"])
        if "cls_token_id" in raw:
            self._cls_token_id = int(raw["cls_token_id"])
        if "sep_token_id" in raw:
            self._sep_token_id = int(raw["sep_token_id"])
        if "pad_token_id" in raw:
            self._pad_token_id = int(raw["pad_token_id"])
        if "unk_token_id" in raw:
            self._unk_token_id = int(raw["unk_token_id"])

        if self._explicit_model_filename is None:
            config_key = "onnx_int8_filename" if self._quantized else "onnx_fp32_filename"
            if config_key in raw and isinstance(raw[config_key], str) and raw[config_key].strip():
                self._model_filename = raw[config_key].strip()

    def load(self) -> None:
        """Lazily import ONNX/HF dependencies, verify tokenizer/config, and load session."""
        ort = self._lazy_import("onnxruntime")
        tokenizers_mod = self._lazy_import("tokenizers")
        np_mod = self._lazy_import("numpy")
        model_path, tokenizer_path, config_path = self._resolve_artifacts()

        if config_path is not None:
            self._apply_config_file(config_path)

        try:
            tokenizer = tokenizers_mod.Tokenizer.from_file(str(tokenizer_path))
            if hasattr(tokenizer, "no_truncation"):
                tokenizer.no_truncation()
            elif hasattr(tokenizer, "truncation"):
                tokenizer.truncation = None
            if hasattr(tokenizer, "no_padding"):
                tokenizer.no_padding()
            elif hasattr(tokenizer, "padding"):
                tokenizer.padding = None
            if hasattr(tokenizer, "compile") and not hasattr(tokenizer, "encode"):
                tokenizer = tokenizer.compile()
            self._verify_special_tokens(tokenizer)

            session_kwargs: dict[str, Any] = {"providers": list(self._providers)}
            if hasattr(ort, "SessionOptions"):
                sess_options = ort.SessionOptions()
                if hasattr(ort, "GraphOptimizationLevel"):
                    sess_options.graph_optimization_level = (
                        ort.GraphOptimizationLevel.ORT_ENABLE_ALL
                    )
                if hasattr(ort, "ExecutionMode"):
                    sess_options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
                sess_options.intra_op_num_threads = self._intra_op_num_threads
                sess_options.inter_op_num_threads = self._inter_op_num_threads
                session_kwargs["sess_options"] = sess_options

            session = ort.InferenceSession(str(model_path), **session_kwargs)
        except BoundaryDetectionError:
            self._session = None
            self._tokenizer = None
            raise
        except Exception as exc:
            self._session = None
            self._tokenizer = None
            raise BoundaryDetectionError(
                f"Failed to initialize ONNX boundary detector from {model_path}: {exc}"
            ) from exc

        self._tokenizer = tokenizer
        self._session = session
        self._numpy = np_mod

    def _verify_special_tokens(self, tokenizer: Any) -> None:
        """Verify special token IDs in ``tokenizer.json`` match config expectations."""
        checks = (
            ("[CLS]", self._cls_token_id),
            ("[SEP]", self._sep_token_id),
            ("[PAD]", self._pad_token_id),
        )
        for token_str, expected_id in checks:
            actual_id = tokenizer.token_to_id(token_str)
            if actual_id is not None and int(actual_id) != expected_id:
                raise BoundaryDetectionError(
                    f"Tokenizer special token {token_str} ID ({actual_id}) does not match "
                    f"configured ID ({expected_id})."
                )

    def predict_boundaries(self, blocks: Sequence[Block]) -> list[float]:
        """Predict boundary probabilities in ``[0.0, 1.0]`` aligned with ``blocks``.

        Index ``0`` is always ``0.0``.
        """
        if not blocks:
            return []

        if not self.is_loaded:
            self.load()

        if len(blocks) == 1:
            return [0.0]

        np_mod = self._numpy if self._numpy is not None else self._lazy_import("numpy")
        texts = [block.content for block in blocks]

        def _tokenize(text: str) -> list[int]:
            encoded = self._tokenizer.encode(text, add_special_tokens=False)
            return [int(tok_id) for tok_id in encoded.ids]

        try:
            windows = pack_inference_windows(
                texts,
                _tokenize,
                max_seq_len=self._max_seq_len,
                left_context_units=self._left_context_units,
                right_context_units=self._right_context_units,
                max_unit_tokens=self._max_unit_tokens,
                cls_token_id=self._cls_token_id,
                sep_token_id=self._sep_token_id,
                unk_token_id=self._unk_token_id,
            )

            input_names = {inp.name for inp in self._session.get_inputs()}
            window_logits: list[list[list[float]]] = []
            for start in range(0, len(windows), self._max_batch_size):
                batch_windows = windows[start : start + self._max_batch_size]
                batch_ids, batch_mask = pad_window_batch(
                    batch_windows,
                    pad_token_id=self._pad_token_id,
                )
                feed: dict[str, Any] = {
                    "input_ids": np_mod.asarray(batch_ids, dtype=np_mod.int64),
                    "attention_mask": np_mod.asarray(batch_mask, dtype=np_mod.int64),
                }
                if "token_type_ids" in input_names:
                    seq_width = len(batch_ids[0])
                    feed["token_type_ids"] = np_mod.zeros(
                        (len(batch_windows), seq_width),
                        dtype=np_mod.int64,
                    )
                outputs = self._session.run(None, feed)
                batch_logits_list: list[list[list[float]]] = outputs[0].tolist()
                for window, seq_logits in zip(batch_windows, batch_logits_list, strict=True):
                    window_logits.append(seq_logits[: len(window.input_ids)])

            probs = reconstruct_unit_probabilities(len(blocks), windows, window_logits)
            if self._use_structural_headings:
                for idx in range(1, len(blocks)):
                    if blocks[idx].block_type == BlockType.HEADING:
                        probs[idx] = 1.0
            return probs
        except BoundaryDetectionError:
            raise
        except Exception as exc:
            raise BoundaryDetectionError(
                f"ONNX boundary prediction failed: {exc}"
            ) from exc

    def _resolve_artifacts(self) -> tuple[Path, Path, Path | None]:
        candidate = Path(self._model_id_or_path)
        if not self._force_hub and candidate.exists():
            if candidate.is_file():
                base_dir = candidate.parent
                config_path = base_dir / self._config_filename
                if config_path.is_file():
                    self._apply_config_file(config_path)
                model_path = candidate
                tokenizer_path = base_dir / self._tokenizer_filename
            else:
                base_dir = candidate
                config_path = base_dir / self._config_filename
                if config_path.is_file():
                    self._apply_config_file(config_path)
                model_path = base_dir / self._model_filename
                tokenizer_path = base_dir / self._tokenizer_filename

            if not model_path.is_file():
                raise BoundaryDetectionError(f"ONNX model file not found at {model_path}.")
            if not tokenizer_path.is_file():
                raise BoundaryDetectionError(f"Tokenizer file not found at {tokenizer_path}.")
            return model_path, tokenizer_path, (config_path if config_path.is_file() else None)

        if self._force_local:
            raise BoundaryDetectionError(
                f"Local ONNX model path does not exist: {self._model_id_or_path}."
            )

        hf_hub = self._lazy_import("huggingface_hub")
        cache_dir_str = str(self._cache_dir) if self._cache_dir is not None else None
        selected_model_file = (
            self._model_filename
            if self._explicit_model_filename is not None
            else ("model_int8.onnx" if self._quantized else "model.onnx")
        )
        allow_patterns = list(
            dict.fromkeys(
                [
                    "config.json",
                    selected_model_file,
                    self._tokenizer_filename,
                    "tokenizer_config.json",
                    self._config_filename,
                ]
            )
        )
        try:
            snapshot_dir = Path(
                hf_hub.snapshot_download(
                    repo_id=str(self._model_id_or_path),
                    revision=self._revision,
                    cache_dir=cache_dir_str,
                    allow_patterns=allow_patterns,
                )
            )
        except Exception as exc:
            raise BoundaryDetectionError(
                f"Failed to download ONNX artifacts from Hugging Face Hub repo "
                f"{self._model_id_or_path!r}: {exc}"
            ) from exc

        config_path = snapshot_dir / self._config_filename
        if not config_path.is_file():
            config_path = snapshot_dir / "config.json"
        if config_path.is_file():
            self._apply_config_file(config_path)

        model_path = snapshot_dir / self._model_filename
        tokenizer_path = snapshot_dir / self._tokenizer_filename
        if not model_path.is_file():
            raise BoundaryDetectionError(
                f"ONNX model file {self._model_filename!r} not found in downloaded snapshot "
                f"{snapshot_dir}."
            )
        if not tokenizer_path.is_file():
            raise BoundaryDetectionError(
                f"Tokenizer file {self._tokenizer_filename!r} not found in downloaded snapshot "
                f"{snapshot_dir}."
            )
        return model_path, tokenizer_path, (config_path if config_path.is_file() else None)

    @staticmethod
    def _lazy_import(module_name: str) -> Any:
        try:
            return importlib.import_module(module_name)
        except ImportError as exc:
            raise BoundaryDetectionError(
                f"Optional dependency {module_name!r} is required for OnnxBoundaryDetector. "
                "Install with: pip install 'porul-chunker[onnx]'"
            ) from exc
