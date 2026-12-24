"""Hexagonal Architecture Port interfaces (runtime-checkable typing Protocols)."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Protocol, runtime_checkable

from porul_chunker.core.models import Block, DocumentIR


@runtime_checkable
class DocumentParserPort(Protocol):
    """Port for adapters that parse a source file or raw text into DocumentIR."""

    @property
    def supported_extensions(self) -> tuple[str, ...]:
        """Normalized file extensions (e.g. ('.md', '.markdown')) handled by this parser."""
        ...

    def parse(self, source: Path | str, *, is_raw_text: bool = False) -> DocumentIR:
        """Parse a file path or raw text string into an immutable DocumentIR."""
        ...


@runtime_checkable
class BoundaryDetectorPort(Protocol):
    """Port for adapters that predict semantic split probabilities across blocks."""

    def predict_boundaries(self, blocks: Sequence[Block]) -> list[float]:
        """Return boundary probabilities in [0.0, 1.0] aligned with ``blocks``.

        Index 0 is always ``0.0`` because no boundary precedes the first block.
        """
        ...


@runtime_checkable
class TokenizerPort(Protocol):
    """Port for adapters that count tokens and split text within token budgets."""

    def count_tokens(self, text: str) -> int:
        """Return the exact token count for ``text``."""
        ...

    def split_by_tokens(
        self,
        text: str,
        max_tokens: int,
        overlap_tokens: int = 0,
    ) -> list[str]:
        """Split ``text`` into segments of at most ``max_tokens`` with optional overlap."""
        ...


@runtime_checkable
class ImageSummarizerPort(Protocol):
    """Future v0.2.0 hook for summarizing embedded images into searchable text."""

    def summarize(self, image_bytes: bytes, context: str = "") -> str:
        """Return a concise textual description of ``image_bytes`` given nearby context."""
        ...
