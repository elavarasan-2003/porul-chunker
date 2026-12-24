"""Tiktoken-backed implementation of ``TokenizerPort``."""

from __future__ import annotations

import tiktoken

from porul_chunker.core.exceptions import TokenizerError


class TiktokenTokenizer:
    """``TokenizerPort`` adapter backed by OpenAI ``tiktoken`` BPE encodings."""

    def __init__(self, encoding_name: str = "cl100k_base") -> None:
        if not encoding_name or not encoding_name.strip():
            raise TokenizerError("encoding_name must be a non-empty string.")
        self._encoding_name = encoding_name.strip()
        try:
            self._encoding: tiktoken.Encoding = tiktoken.get_encoding(self._encoding_name)
        except Exception as exc:
            raise TokenizerError(
                f"Failed to load tiktoken encoding {self._encoding_name!r}: {exc}"
            ) from exc

    @property
    def encoding_name(self) -> str:
        """Return the configured tiktoken encoding name."""
        return self._encoding_name

    def count_tokens(self, text: str) -> int:
        """Return the exact token count for ``text``."""
        if not text:
            return 0
        try:
            return len(self._encoding.encode(text, disallowed_special=()))
        except Exception as exc:
            raise TokenizerError(f"Failed to count tokens: {exc}") from exc

    def split_by_tokens(
        self,
        text: str,
        max_tokens: int,
        overlap_tokens: int = 0,
    ) -> list[str]:
        """Split ``text`` into segments of at most ``max_tokens`` with optional overlap."""
        if max_tokens <= 0:
            raise TokenizerError(f"max_tokens must be positive, got {max_tokens}.")
        if overlap_tokens < 0:
            raise TokenizerError(f"overlap_tokens must be non-negative, got {overlap_tokens}.")
        if overlap_tokens >= max_tokens:
            raise TokenizerError(
                f"overlap_tokens ({overlap_tokens}) must be strictly less than "
                f"max_tokens ({max_tokens})."
            )

        if not text:
            return []

        try:
            tokens = self._encoding.encode(text, disallowed_special=())
        except Exception as exc:
            raise TokenizerError(f"Failed to encode text for splitting: {exc}") from exc

        if not tokens:
            return []
        if len(tokens) <= max_tokens:
            return [text]

        step = max_tokens - overlap_tokens
        segments: list[str] = []
        total = len(tokens)
        start = 0

        while start < total:
            end = min(start + max_tokens, total)
            decoded = self._encoding.decode(tokens[start:end])
            if decoded:
                segments.append(decoded)
            if end >= total:
                break
            start += step

        return segments
