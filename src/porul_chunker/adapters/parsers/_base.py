"""Shared helpers for document parser adapters."""

from __future__ import annotations

import hashlib
import importlib
from collections.abc import Sequence
from pathlib import Path
from types import ModuleType

from porul_chunker.core.exceptions import DocumentParseError


class MissingDependencyError(DocumentParseError):
    """Raised when an optional parser dependency is not installed."""

    def __init__(self, *, package: str, extra: str, parser_name: str) -> None:
        self.package = package
        self.extra = extra
        self.parser_name = parser_name
        super().__init__(
            f"{parser_name} requires optional dependency {package!r}. "
            f"Install it with: pip install 'porul-chunker[{extra}]'"
        )


class HeadingTracker:
    """Maintains a hierarchical heading path stack across document blocks."""

    def __init__(self) -> None:
        self._stack: list[tuple[int, str]] = []

    @property
    def current_path(self) -> tuple[str, ...]:
        """Return the current active heading breadcrumb tuple."""
        return tuple(title for _, title in self._stack)

    def update(self, level: int, title: str) -> tuple[str, ...]:
        """Push a heading at ``level`` (popping >= levels) and return the new path."""
        cleaned = " ".join(title.split())
        if not cleaned:
            return self.current_path

        normalized_level = max(1, level)
        while self._stack and self._stack[-1][0] >= normalized_level:
            self._stack.pop()
        self._stack.append((normalized_level, cleaned))
        return self.current_path


def make_doc_id(doc_format: str, key: str) -> str:
    """Return a deterministic document identifier derived from format and key."""
    digest = hashlib.sha256(key.encode("utf-8")).hexdigest()[:12]
    return f"{doc_format}-{digest}"


def make_block_id(doc_id: str, index: int) -> str:
    """Return a deterministic, unique block identifier within a document."""
    return f"{doc_id}-blk-{index:04d}"


def resolve_file_path(source: Path | str) -> Path:
    """Validate and resolve a file path input, wrapping errors in ``DocumentParseError``."""
    if not isinstance(source, str | Path):
        raise DocumentParseError(f"Expected str or Path source, got {type(source).__name__}.")
    path = Path(source)
    if not path.exists():
        raise DocumentParseError(f"Document file does not exist: {path}")
    if not path.is_file():
        raise DocumentParseError(f"Document path is not a file: {path}")
    return path


def read_utf8_text(source: Path | str, *, is_raw_text: bool) -> tuple[str, str]:
    """Read UTF-8 text from raw string or file path, returning ``(text, source_label)``."""
    if is_raw_text:
        if not isinstance(source, str):
            raise DocumentParseError(
                f"Raw text parsing requires a str source, got {type(source).__name__}."
            )
        return source, "<raw_text>"

    path = resolve_file_path(source)
    try:
        text = path.read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError) as exc:
        raise DocumentParseError(f"Failed to read UTF-8 file {path}: {exc}") from exc
    return text, str(path)


def import_optional_module(
    module_name: str,
    *,
    package: str,
    extra: str,
    parser_name: str,
) -> ModuleType:
    """Lazy-import an optional dependency or raise ``MissingDependencyError``."""
    try:
        return importlib.import_module(module_name)
    except ImportError as exc:
        raise MissingDependencyError(
            package=package,
            extra=extra,
            parser_name=parser_name,
        ) from exc


def format_markdown_table(rows: Sequence[Sequence[str]]) -> str:
    """Format tabular rows into a normalized GitHub-Flavored Markdown table."""
    cleaned_rows: list[list[str]] = []
    for row in rows:
        normalized = [" ".join(cell.split()).replace("|", "\\|") for cell in row]
        if any(normalized):
            cleaned_rows.append(normalized)

    if not cleaned_rows:
        return ""

    num_cols = max(len(row) for row in cleaned_rows)
    padded = [row + [""] * (num_cols - len(row)) for row in cleaned_rows]

    header = padded[0]
    separator = ["---"] * num_cols
    lines = [
        "| " + " | ".join(header) + " |",
        "| " + " | ".join(separator) + " |",
    ]
    for data_row in padded[1:]:
        lines.append("| " + " | ".join(data_row) + " |")
    return "\n".join(lines)


def format_fenced_code(code: str, language: str | None = None) -> str:
    """Wrap raw code in a Markdown fenced code block using a non-colliding fence."""
    body = code.strip("\r\n")
    fence = "```"
    while fence in body:
        fence += "`"
    info = language.strip() if language else ""
    return f"{fence}{info}\n{body}\n{fence}"
