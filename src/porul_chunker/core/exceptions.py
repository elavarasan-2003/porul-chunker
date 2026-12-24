"""Typed domain exception hierarchy for porul-chunker."""

from __future__ import annotations


class PorulChunkerError(Exception):
    """Base exception for all domain errors raised by porul-chunker."""


class ConfigurationError(PorulChunkerError):
    """Raised when chunker configuration is invalid."""


class ParserRegistrationError(PorulChunkerError):
    """Raised when registering an invalid or conflicting parser adapter."""


class UnsupportedFormatError(PorulChunkerError):
    """Raised when no parser adapter is registered for a document format or extension."""

    def __init__(
        self,
        extension: str,
        *,
        available_extensions: tuple[str, ...] = (),
        message: str | None = None,
    ) -> None:
        self.extension = extension
        self.available_extensions = available_extensions
        if message is None:
            registered = ", ".join(available_extensions) if available_extensions else "none"
            message = (
                f"Unsupported document format or extension {extension!r}. "
                f"Registered extensions: {registered}."
            )
        super().__init__(message)


class DocumentParseError(PorulChunkerError):
    """Raised when a document parser adapter fails to parse a source."""


class BoundaryDetectionError(PorulChunkerError):
    """Raised when a boundary detector fails or returns invalid predictions."""


class TokenizerError(PorulChunkerError):
    """Raised when tokenization or token-based splitting fails."""


class ImageSummarizationError(PorulChunkerError):
    """Raised when an image summarizer adapter fails to summarize an image."""
