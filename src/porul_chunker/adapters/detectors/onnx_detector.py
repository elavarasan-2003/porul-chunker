"""Phase 2 ONNX Runtime + Hugging Face Hub stub for ``BoundaryDetectorPort``."""

from __future__ import annotations

import importlib
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from porul_chunker.core.exceptions import BoundaryDetectionError
from porul_chunker.core.models import Block


class OnnxBoundaryDetector:
    """Lazy-loading ONNX ``BoundaryDetectorPort`` stub for Phase 2 neural weights.

    Optional dependencies (``onnxruntime``, ``tokenizers``, ``huggingface-hub``) are
    imported lazily inside :meth:`load` so Phase 1 environments without ``[onnx]``
    extras remain lightweight.
    """

    def __init__(
        self,
        model_id_or_path: str | Path = "porul-chunker/boundary-detector-v1",
        *,
        model_filename: str = "model.onnx",
        tokenizer_filename: str = "tokenizer.json",
        revision: str | None = None,
        cache_dir: Path | None = None,
        providers: Sequence[str] | None = None,
        max_length: int = 512,
    ) -> None:
        if max_length <= 0:
            raise BoundaryDetectionError(f"max_length must be positive, got {max_length}.")
        self._model_id_or_path = model_id_or_path
        self._model_filename = model_filename
        self._tokenizer_filename = tokenizer_filename
        self._revision = revision
        self._cache_dir = Path(cache_dir) if cache_dir is not None else None
        self._providers = tuple(providers) if providers is not None else ("CPUExecutionProvider",)
        self._max_length = max_length
        self._session: Any = None
        self._tokenizer: Any = None

    @property
    def model_id_or_path(self) -> str | Path:
        """Configured local directory or Hugging Face Hub repository ID."""
        return self._model_id_or_path

    @property
    def is_loaded(self) -> bool:
        """Return ``True`` when both ONNX session and tokenizer have been initialized."""
        return self._session is not None and self._tokenizer is not None

    def load(self) -> None:
        """Lazily import ONNX/HF dependencies and load model artifacts.

        Raises:
            BoundaryDetectionError: If optional ``[onnx]`` dependencies are missing,
                local artifacts do not exist, or Hugging Face Hub download fails.
        """
        ort = self._lazy_import("onnxruntime")
        tokenizers_mod = self._lazy_import("tokenizers")
        model_path, tokenizer_path = self._resolve_artifacts()

        try:
            self._session = ort.InferenceSession(
                str(model_path),
                providers=list(self._providers),
            )
            self._tokenizer = tokenizers_mod.Tokenizer.from_file(str(tokenizer_path))
        except Exception as exc:
            self._session = None
            self._tokenizer = None
            raise BoundaryDetectionError(
                f"Failed to initialize ONNX boundary detector from {model_path}: {exc}"
            ) from exc

    def predict_boundaries(self, blocks: Sequence[Block]) -> list[float]:
        """Predict boundary probabilities in ``[0.0, 1.0]`` aligned with ``blocks``.

        Phase 2 neural inference is not yet attached. Calls :meth:`load` when needed
        (raising :class:`BoundaryDetectionError` if ``[onnx]`` dependencies or model
        weights are unavailable) and raises :class:`NotImplementedError` until Phase 2
        feature encoding and logits post-processing are finalized.
        """
        if not blocks:
            return []

        if not self.is_loaded:
            self.load()

        raise NotImplementedError(
            "OnnxBoundaryDetector Phase 2 inference is not yet attached. "
            "Use HeuristicBoundaryDetector for Phase 1 boundary detection."
        )

    def _resolve_artifacts(self) -> tuple[Path, Path]:
        candidate = Path(self._model_id_or_path)
        if candidate.exists():
            if candidate.is_file():
                model_path = candidate
                tokenizer_path = candidate.parent / self._tokenizer_filename
            else:
                model_path = candidate / self._model_filename
                tokenizer_path = candidate / self._tokenizer_filename

            if not model_path.is_file():
                raise BoundaryDetectionError(
                    f"ONNX model file not found at {model_path}."
                )
            if not tokenizer_path.is_file():
                raise BoundaryDetectionError(
                    f"Tokenizer file not found at {tokenizer_path}."
                )
            return model_path, tokenizer_path

        if isinstance(self._model_id_or_path, Path):
            raise BoundaryDetectionError(
                f"Local ONNX model path does not exist: {self._model_id_or_path}."
            )

        hf_hub = self._lazy_import("huggingface_hub")
        cache_dir_str = str(self._cache_dir) if self._cache_dir is not None else None
        try:
            model_file = hf_hub.hf_hub_download(
                repo_id=self._model_id_or_path,
                filename=self._model_filename,
                revision=self._revision,
                cache_dir=cache_dir_str,
            )
            tokenizer_file = hf_hub.hf_hub_download(
                repo_id=self._model_id_or_path,
                filename=self._tokenizer_filename,
                revision=self._revision,
                cache_dir=cache_dir_str,
            )
        except Exception as exc:
            raise BoundaryDetectionError(
                f"Failed to fetch ONNX artifacts from Hugging Face Hub repo "
                f"{self._model_id_or_path!r}: {exc}"
            ) from exc

        return Path(model_file), Path(tokenizer_file)

    @staticmethod
    def _lazy_import(module_name: str) -> Any:
        try:
            return importlib.import_module(module_name)
        except ImportError as exc:
            raise BoundaryDetectionError(
                f"Optional dependency {module_name!r} is required for OnnxBoundaryDetector. "
                "Install with: pip install 'porul-chunker[onnx]'"
            ) from exc
