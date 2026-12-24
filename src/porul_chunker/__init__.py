"""porul-chunker: Structure-aware, adaptive RAG chunking library."""

from __future__ import annotations

from porul_chunker.core import (
    Block,
    BlockType,
    BoundaryDetectionError,
    BoundaryDetectorPort,
    ChunkerConfig,
    ChunkMetadata,
    ConfigurationError,
    DocumentIR,
    DocumentParseError,
    DocumentParserPort,
    ImageSummarizationError,
    ImageSummarizerPort,
    ParserRegistrationError,
    ParserRegistry,
    PorulChunk,
    PorulChunkerError,
    TokenizerError,
    TokenizerPort,
    UnsupportedFormatError,
)
from porul_chunker.pipeline import PorulChunker

__version__ = "0.1.0"

__all__ = [
    "Block",
    "BlockType",
    "BoundaryDetectionError",
    "BoundaryDetectorPort",
    "ChunkMetadata",
    "ChunkerConfig",
    "ConfigurationError",
    "DocumentIR",
    "DocumentParseError",
    "DocumentParserPort",
    "ImageSummarizationError",
    "ImageSummarizerPort",
    "ParserRegistrationError",
    "ParserRegistry",
    "PorulChunk",
    "PorulChunker",
    "PorulChunkerError",
    "TokenizerError",
    "TokenizerPort",
    "UnsupportedFormatError",
    "__version__",
]
