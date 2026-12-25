"""Public ``PorulChunker`` pipeline facade."""

from __future__ import annotations

from pathlib import Path

from porul_chunker.adapters.detectors import HeuristicBoundaryDetector, OnnxBoundaryDetector
from porul_chunker.adapters.parsers import register_default_parsers
from porul_chunker.adapters.tokenizers import TiktokenTokenizer
from porul_chunker.core.config import ChunkerConfig
from porul_chunker.core.exceptions import BoundaryDetectionError, DocumentParseError
from porul_chunker.core.models import DocumentIR, PorulChunk
from porul_chunker.core.ports import (
    BoundaryDetectorPort,
    ImageSummarizerPort,
    TokenizerPort,
)
from porul_chunker.core.registry import ParserRegistry
from porul_chunker.pipeline.chunk_assembler import ChunkAssembler


class PorulChunker:
    """High-level orchestration facade for structure-aware document chunking."""

    def __init__(
        self,
        config: ChunkerConfig | None = None,
        registry: ParserRegistry | None = None,
        detector: BoundaryDetectorPort | str | None = None,
        tokenizer: TokenizerPort | None = None,
        image_summarizer: ImageSummarizerPort | None = None,
        *,
        model_path: str | Path | None = None,
        repo_id: str | None = None,
        quantized: bool = True,
    ) -> None:
        resolved_detector = self._resolve_detector(
            detector=detector,
            model_path=model_path,
            repo_id=repo_id,
            quantized=quantized,
        )

        if config is None:
            if isinstance(resolved_detector, OnnxBoundaryDetector):
                if not resolved_detector.porul_config and (
                    repo_id is not None or not Path(resolved_detector.model_id_or_path).exists()
                ):
                    resolved_detector.load()
                self.config = ChunkerConfig(
                    boundary_threshold=resolved_detector.optimal_threshold
                )
            else:
                self.config = ChunkerConfig()
        else:
            self.config = config

        if registry is None:
            registry = ParserRegistry()
            register_default_parsers(registry)
        self.registry = registry

        self.detector: BoundaryDetectorPort = resolved_detector
        self.tokenizer: TokenizerPort = (
            tokenizer
            if tokenizer is not None
            else TiktokenTokenizer(self.config.tokenizer_name)
        )
        self.image_summarizer = image_summarizer
        self._assembler = ChunkAssembler(
            config=self.config,
            detector=self.detector,
            tokenizer=self.tokenizer,
            image_summarizer=self.image_summarizer,
        )

    @staticmethod
    def _resolve_detector(
        *,
        detector: BoundaryDetectorPort | str | None,
        model_path: str | Path | None,
        repo_id: str | None,
        quantized: bool,
    ) -> BoundaryDetectorPort:
        if isinstance(detector, str):
            kind = detector.strip().lower()
            if kind == "heuristic":
                if model_path is not None or repo_id is not None:
                    raise BoundaryDetectionError(
                        "Cannot specify model_path or repo_id when detector='heuristic'."
                    )
                return HeuristicBoundaryDetector()
            if kind == "onnx":
                return OnnxBoundaryDetector(
                    model_path=model_path,
                    repo_id=repo_id,
                    quantized=quantized,
                )
            raise BoundaryDetectionError(
                f"Unknown detector {detector!r}. Expected 'heuristic' or 'onnx'."
            )

        if detector is not None:
            if model_path is not None or repo_id is not None:
                raise BoundaryDetectionError(
                    "Cannot specify model_path or repo_id alongside an explicit detector."
                )
            return detector

        if model_path is not None or repo_id is not None:
            return OnnxBoundaryDetector(
                model_path=model_path,
                repo_id=repo_id,
                quantized=quantized,
            )

        return HeuristicBoundaryDetector()

    def chunk_document(self, doc: DocumentIR) -> list[PorulChunk]:
        """Chunk a pre-parsed :class:`DocumentIR` into :class:`PorulChunk` instances."""
        return self._assembler.assemble(doc)

    def chunk_text(self, text: str, format: str = "md") -> list[PorulChunk]:
        """Parse raw ``text`` in ``format`` and return assembled :class:`PorulChunk`s."""
        parser = self.registry.get_parser(format)
        if not text.strip():
            return []
        doc = parser.parse(text, is_raw_text=True)
        return self.chunk_document(doc)

    def chunk_file(self, path: Path | str) -> list[PorulChunk]:
        """Parse the document at ``path`` and return assembled :class:`PorulChunk`s."""
        file_path = Path(path)
        parser = self.registry.get_parser(file_path)
        if not file_path.is_file():
            raise DocumentParseError(f"Document file does not exist: {file_path}")
        doc = parser.parse(file_path, is_raw_text=False)
        return self.chunk_document(doc)
