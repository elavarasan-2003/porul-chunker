"""Core domain contracts, ports, configuration, exceptions, and parser registry."""

from __future__ import annotations

from porul_chunker.core.config import ChunkerConfig
from porul_chunker.core.exceptions import (
    BoundaryDetectionError,
    ConfigurationError,
    DocumentParseError,
    ImageSummarizationError,
    ParserRegistrationError,
    PorulChunkerError,
    TokenizerError,
    UnsupportedFormatError,
)
from porul_chunker.core.models import (
    Block,
    BlockType,
    ChunkMetadata,
    DocumentIR,
    PorulChunk,
)
from porul_chunker.core.ports import (
    BoundaryDetectorPort,
    DocumentParserPort,
    ImageSummarizerPort,
    TokenizerPort,
)
from porul_chunker.core.registry import ParserRegistry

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
    "PorulChunkerError",
    "TokenizerError",
    "TokenizerPort",
    "UnsupportedFormatError",
]
