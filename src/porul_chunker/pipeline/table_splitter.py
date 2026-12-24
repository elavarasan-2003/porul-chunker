"""Row-wise Markdown table splitter preserving header and separator rows."""

from __future__ import annotations

import re

from porul_chunker.core.exceptions import ConfigurationError
from porul_chunker.core.ports import TokenizerPort

_SEPARATOR_CELL_RE = re.compile(r"^:?-{1,}:?$")


def _is_separator_row(line: str) -> bool:
    """Return ``True`` if ``line`` looks like a GFM Markdown table separator row."""
    if "|" not in line:
        return False
    stripped = line.strip()
    if stripped.startswith("|"):
        stripped = stripped[1:]
    if stripped.endswith("|"):
        stripped = stripped[:-1]
    cells = [cell.strip() for cell in stripped.split("|")]
    return bool(cells) and all(_SEPARATOR_CELL_RE.match(cell) for cell in cells)


def _parse_markdown_table(table_content: str) -> tuple[str, str, list[str]] | None:
    """Extract ``(header_row, separator_row, data_rows)`` or ``None`` if not GFM."""
    lines = [line.rstrip() for line in table_content.strip().splitlines() if line.strip()]
    if len(lines) < 3:
        return None
    header, separator = lines[0], lines[1]
    if "|" not in header or not _is_separator_row(separator):
        return None
    return header, separator, lines[2:]


def _split_plain_lines(
    content: str,
    max_tokens: int,
    tokenizer: TokenizerPort,
) -> list[str]:
    """Fallback splitter for malformed or header-only tables."""
    lines = [line.rstrip() for line in content.strip().splitlines() if line.strip()]
    if not lines:
        return []
    if len(lines) <= 2:
        return tokenizer.split_by_tokens("\n".join(lines), max_tokens)

    chunks: list[str] = []
    current: list[str] = []
    for line in lines:
        candidate = "\n".join([*current, line])
        if tokenizer.count_tokens(candidate) <= max_tokens:
            current.append(line)
            continue
        if current:
            chunks.append("\n".join(current))
            current = []
        if tokenizer.count_tokens(line) <= max_tokens:
            current = [line]
        else:
            chunks.extend(tokenizer.split_by_tokens(line, max_tokens))
    if current:
        chunks.append("\n".join(current))
    return chunks


def split_markdown_table(
    table_content: str,
    max_tokens: int,
    tokenizer: TokenizerPort,
) -> list[str]:
    """Split an oversized Markdown table row-wise within ``max_tokens``.

    Every emitted sub-chunk repeats the Markdown header row and separator row at
    the top. If ``table_content`` already fits within ``max_tokens``, it is
    returned as a single-element list unchanged (stripped of outer whitespace).
    """
    if max_tokens <= 0:
        raise ConfigurationError(f"max_tokens must be positive, got {max_tokens}.")

    cleaned = table_content.strip()
    if not cleaned:
        return []

    if tokenizer.count_tokens(cleaned) <= max_tokens:
        return [cleaned]

    parsed = _parse_markdown_table(cleaned)
    if parsed is None:
        return _split_plain_lines(cleaned, max_tokens, tokenizer)

    header, separator, data_rows = parsed
    header_block = f"{header}\n{separator}"

    sub_tables: list[str] = []
    current_rows: list[str] = []

    for row in data_rows:
        candidate = "\n".join([header, separator, *current_rows, row])
        if tokenizer.count_tokens(candidate) <= max_tokens:
            current_rows.append(row)
            continue

        if current_rows:
            sub_tables.append("\n".join([header, separator, *current_rows]))
            current_rows = []

        single_row_table = f"{header_block}\n{row}"
        if tokenizer.count_tokens(single_row_table) <= max_tokens:
            current_rows = [row]
        else:
            # Keep single oversized row paired with header/separator to preserve table validity.
            sub_tables.append(single_row_table)

    if current_rows:
        sub_tables.append("\n".join([header, separator, *current_rows]))

    return sub_tables
