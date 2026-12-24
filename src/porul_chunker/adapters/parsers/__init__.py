"""Document parser adapters and default registry registration."""

from __future__ import annotations

from porul_chunker.adapters.parsers._base import MissingDependencyError
from porul_chunker.adapters.parsers.docx_parser import DocxParser
from porul_chunker.adapters.parsers.html_parser import HtmlParser
from porul_chunker.adapters.parsers.markdown_parser import MarkdownParser
from porul_chunker.adapters.parsers.pdf_parser import PdfParser
from porul_chunker.core.registry import ParserRegistry

__all__ = [
    "DocxParser",
    "HtmlParser",
    "MarkdownParser",
    "MissingDependencyError",
    "PdfParser",
    "register_default_parsers",
]


def register_default_parsers(
    registry: ParserRegistry,
    *,
    overwrite: bool = False,
) -> None:
    """Register all built-in document parser adapters on ``registry``."""
    for parser in (
        MarkdownParser(),
        HtmlParser(),
        DocxParser(),
        PdfParser(),
    ):
        registry.register(parser, overwrite=overwrite)
