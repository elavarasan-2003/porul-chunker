"""Public ``PorulChunker`` pipeline facade."""

from __future__ import annotations

from pathlib import Path

from porul_chunker.adapters.detectors import HeuristicBoundaryDetector
from porul_chunker.adapters.parsers import register_default_parsers
from porul_chunker.adapters.tokenizers import TiktokenTokenizer
from porul_chunker.core.config import ChunkerConfig
from porul_chunker.core.exceptions import DocumentParseError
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
        detector: BoundaryDetectorPort | None = None,
        tokenizer: TokenizerPort | None = None,
        image_summarizer: ImageSummarizerPort | None = None,
    ) -> None:
        self.config = config if config is not None else ChunkerConfig()

        if registry is None:
            registry = ParserRegistry()
            register_default_parsers(registry)
        self.registry = registry

        self.detector: BoundaryDetectorPort = (
            detector if detector is not None else HeuristicBoundaryDetector()
        )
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
