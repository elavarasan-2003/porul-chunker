"""Registry pattern mapping normalized document extensions to parser adapters."""

from __future__ import annotations

from pathlib import Path

from porul_chunker.core.exceptions import ParserRegistrationError, UnsupportedFormatError
from porul_chunker.core.ports import DocumentParserPort


def _normalize_extension(value: str, *, for_registration: bool = False) -> str:
    """Normalize a bare extension or path-like string to a lowercase dotted extension."""
    cleaned = value.strip()
    if not cleaned:
        return ""

    if for_registration:
        ext = cleaned if cleaned.startswith(".") else f".{cleaned}"
        return ext.lower()

    # Handle bare extensions (".md", "md") as well as filenames/paths ("a/b.pdf", "doc.HTML").
    if (
        cleaned.startswith(".")
        and "/" not in cleaned
        and "\\" not in cleaned
        and cleaned.count(".") == 1
    ):
        return cleaned.lower()

    if "." in cleaned or "/" in cleaned or "\\" in cleaned:
        return Path(cleaned).suffix.lower()

    return f".{cleaned.lower()}"


class ParserRegistry:
    """Maps normalized file extensions (e.g. ``'.pdf'``) to ``DocumentParserPort`` adapters."""

    def __init__(self) -> None:
        self._parsers: dict[str, DocumentParserPort] = {}

    def register(self, parser: DocumentParserPort, *, overwrite: bool = False) -> None:
        """Register a parser adapter for all of its ``supported_extensions``.

        Validation runs across all extensions before mutating the registry so failed
        registrations never leave partial entries behind.
        """
        if not isinstance(parser, DocumentParserPort):
            raise ParserRegistrationError(
                f"Object {parser!r} does not satisfy the DocumentParserPort protocol."
            )

        raw_extensions = parser.supported_extensions
        if not raw_extensions:
            raise ParserRegistrationError(
                f"Parser {type(parser).__name__} must declare at least one supported extension."
            )

        normalized: list[str] = []
        for raw_ext in raw_extensions:
            ext = _normalize_extension(raw_ext, for_registration=True)
            if not ext or ext == "." or "/" in ext or "\\" in ext:
                raise ParserRegistrationError(
                    f"Invalid file extension {raw_ext!r} declared by {type(parser).__name__}."
                )
            if ext not in normalized:
                normalized.append(ext)

        if not overwrite:
            conflicts = [ext for ext in normalized if ext in self._parsers]
            if conflicts:
                joined = ", ".join(conflicts)
                raise ParserRegistrationError(
                    f"Extension(s) already registered: {joined}. Pass overwrite=True to replace."
                )

        for ext in normalized:
            self._parsers[ext] = parser

    def unregister(self, extension: str) -> DocumentParserPort | None:
        """Remove and return the parser registered for ``extension``, if present."""
        ext = _normalize_extension(extension, for_registration=True)
        return self._parsers.pop(ext, None)

    def get_parser(self, extension_or_path: str | Path) -> DocumentParserPort:
        """Resolve a parser adapter from an extension ('.md', 'md') or file path."""
        ext = (
            extension_or_path.suffix.lower()
            if isinstance(extension_or_path, Path)
            else _normalize_extension(extension_or_path)
        )
        if not ext or ext == ".":
            raise UnsupportedFormatError(
                str(extension_or_path),
                available_extensions=self.supported_extensions,
            )

        parser = self._parsers.get(ext)
        if parser is None:
            raise UnsupportedFormatError(
                ext,
                available_extensions=self.supported_extensions,
            )
        return parser

    def is_supported(self, extension_or_path: str | Path) -> bool:
        """Return True if a parser adapter is registered for ``extension_or_path``."""
        try:
            self.get_parser(extension_or_path)
        except UnsupportedFormatError:
            return False
        return True

    @property
    def supported_extensions(self) -> tuple[str, ...]:
        """Sorted tuple of all currently registered extensions."""
        return tuple(sorted(self._parsers))

    def clear(self) -> None:
        """Remove all registered parser adapters."""
        self._parsers.clear()

    def __len__(self) -> int:
        return len(self._parsers)

    def __contains__(self, extension_or_path: object) -> bool:
        if not isinstance(extension_or_path, str | Path):
            return False
        return self.is_supported(extension_or_path)
