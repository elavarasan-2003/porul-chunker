"""Convert local Markdown documents into unit-level JSONL datasets for boundary classification.

Each Markdown document is parsed into atomic structural units (headings, paragraphs,
lists, fenced code blocks, and Markdown tables). Fenced code blocks (```` ``` ```` and ``~~~``)
and Markdown tables are always preserved as single atomic units.

During dataset generation, a configurable heading-drop augmentation (default 50%) randomly
removes heading units while preserving the semantic boundary label (``1``) on the
immediately following surviving unit so a neural boundary model learns to detect topic
shifts even when explicit headings are absent.
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Literal

from markdown_it import MarkdownIt
from markdown_it.token import Token

from porul_chunker.adapters.parsers.markdown_parser import (
    clean_heading_text,
    extract_inline_text,
    strip_docs_directives,
)
from porul_chunker.core.models import BlockType

BoundaryLabel = Literal[0, 1]
SplitName = Literal["train", "val", "test"]
SPLIT_NAMES: tuple[SplitName, ...] = ("train", "val", "test")

_COMMENT_PREFIX = "<!--"
_COMMENT_SUFFIX = "-->"


@dataclass(frozen=True)
class ParsedUnit:
    """Single atomic structural unit extracted from a Markdown document."""

    unit_index: int
    text: str
    block_type: str
    heading_path: tuple[str, ...]
    heading_level: int | None = None
    language: str | None = None


@dataclass(frozen=True)
class DatasetRecord:
    """Single JSONL training example representing one document unit and its boundary label."""

    doc_id: str
    unit_index: int
    text: str
    block_type: str
    heading_path: list[str]
    heading_level: int | None
    language: str | None
    label: BoundaryLabel
    heading_dropped_before: bool = False

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-serializable dictionary representation of this record."""
        return asdict(self)

    def to_json_line(self) -> str:
        """Serialize this record as a compact single-line JSON string."""
        return json.dumps(self.to_dict(), ensure_ascii=False)


@dataclass(frozen=True)
class SplitStats:
    """Summary statistics for a single dataset split."""

    split: str
    num_docs: int
    num_units: int
    num_positive: int
    positive_ratio: float


@dataclass(frozen=True)
class DatasetStats:
    """Summary statistics across all splits and the overall dataset."""

    splits: dict[str, SplitStats]
    total_docs: int
    total_units: int
    total_positive: int
    positive_ratio: float


def strip_yaml_frontmatter(text: str) -> str:
    """Strip leading YAML frontmatter delimited by ``---`` lines if present."""
    normalized = text.lstrip("\ufeff").replace("\r\n", "\n").replace("\r", "\n")
    lines = normalized.split("\n")
    if len(lines) < 3 or lines[0].strip() != "---" or lines[1].strip() == "":
        return normalized

    for idx in range(1, len(lines)):
        if lines[idx].strip() in {"---", "..."}:
            return "\n".join(lines[idx + 1 :]).lstrip("\n")

    return normalized


def _extract_slice(lines: Sequence[str], token: Token, *, strip_trailing: bool = True) -> str:
    """Slice raw source lines covered by ``token.map``."""
    if token.map is None:
        return token.content.strip() if strip_trailing else token.content
    start, end = token.map
    sliced = "\n".join(lines[start:end])
    return sliced.strip() if strip_trailing else sliced.rstrip()


def _extract_heading_title(tokens: Sequence[Token], open_idx: int) -> str:
    """Extract clean heading text without leading ``#`` markers or MkDocs anchors."""
    for idx in range(open_idx + 1, len(tokens)):
        tok = tokens[idx]
        if tok.type == "heading_close":
            break
        if tok.type == "inline":
            return clean_heading_text(extract_inline_text(tok))
    return ""


def _extract_clean_paragraph(tokens: Sequence[Token], open_idx: int, close_idx: int) -> str:
    """Extract clean inline text from a paragraph or blockquote token range."""
    parts: list[str] = []
    for idx in range(open_idx + 1, close_idx):
        tok = tokens[idx]
        if tok.type == "inline":
            cleaned = extract_inline_text(tok)
            if cleaned:
                parts.append(cleaned)
    return " ".join(parts).strip()


def _extract_clean_list(
    lines: Sequence[str],
    tokens: Sequence[Token],
    open_idx: int,
    close_idx: int,
) -> str:
    """Extract clean readable list items without inline-code/link word smashing."""
    items: list[str] = []
    for idx in range(open_idx + 1, close_idx):
        tok = tokens[idx]
        if tok.type == "inline":
            cleaned = extract_inline_text(tok)
            if cleaned:
                items.append(f"- {cleaned}")
    if items:
        return "\n".join(items)
    return _extract_slice(lines, tokens[open_idx])


def _find_matching_close(tokens: Sequence[Token], open_idx: int, close_type: str) -> int:
    """Return the index of the matching closing token at the same nesting level."""
    target_level = tokens[open_idx].level
    for idx in range(open_idx + 1, len(tokens)):
        if tokens[idx].type == close_type and tokens[idx].level == target_level:
            return idx
    return len(tokens) - 1


def parse_markdown_units(text: str) -> list[ParsedUnit]:
    """Parse Markdown text into ordered atomic structural units.

    Fenced code blocks (```` ``` ```` and ``~~~``), indented code blocks, and GFM tables
    are always emitted as single atomic units without splitting.
    """
    cleaned = strip_docs_directives(strip_yaml_frontmatter(text))
    if not cleaned.strip():
        return []

    lines = cleaned.split("\n")
    parser = MarkdownIt("commonmark").enable("table")
    tokens = parser.parse(cleaned)

    units: list[ParsedUnit] = []
    heading_stack: list[tuple[int, str]] = []
    idx = 0

    while idx < len(tokens):
        tok = tokens[idx]
        if tok.level != 0:
            idx += 1
            continue

        if tok.type == "heading_open":
            close_idx = _find_matching_close(tokens, idx, "heading_close")
            level = int(tok.tag[1])
            title = _extract_heading_title(tokens, idx)

            if title:
                while heading_stack and heading_stack[-1][0] >= level:
                    heading_stack.pop()
                heading_stack.append((level, title))
                heading_path = tuple(item[1] for item in heading_stack if item[1])
                units.append(
                    ParsedUnit(
                        unit_index=len(units),
                        text=title,
                        block_type=BlockType.HEADING.value,
                        heading_path=heading_path,
                        heading_level=level,
                    )
                )
            idx = close_idx + 1
            continue

        current_path = tuple(item[1] for item in heading_stack if item[1])

        if tok.type in {"fence", "code_block"}:
            raw_code = _extract_slice(lines, tok, strip_trailing=False)
            info_parts = tok.info.strip().split() if tok.info else []
            language = info_parts[0] if info_parts else None
            if raw_code.strip():
                units.append(
                    ParsedUnit(
                        unit_index=len(units),
                        text=raw_code,
                        block_type=BlockType.CODE.value,
                        heading_path=current_path,
                        language=language,
                    )
                )
            idx += 1
            continue

        if tok.type == "table_open":
            close_idx = _find_matching_close(tokens, idx, "table_close")
            raw_table = _extract_slice(lines, tok)
            if raw_table:
                units.append(
                    ParsedUnit(
                        unit_index=len(units),
                        text=raw_table,
                        block_type=BlockType.TABLE.value,
                        heading_path=current_path,
                    )
                )
            idx = close_idx + 1
            continue

        if tok.type in {"bullet_list_open", "ordered_list_open"}:
            close_type = (
                "bullet_list_close" if tok.type == "bullet_list_open" else "ordered_list_close"
            )
            close_idx = _find_matching_close(tokens, idx, close_type)
            raw_list = _extract_clean_list(lines, tokens, idx, close_idx)
            if raw_list:
                units.append(
                    ParsedUnit(
                        unit_index=len(units),
                        text=raw_list,
                        block_type=BlockType.LIST.value,
                        heading_path=current_path,
                    )
                )
            idx = close_idx + 1
            continue

        if tok.type in {"paragraph_open", "blockquote_open"}:
            close_type = "paragraph_close" if tok.type == "paragraph_open" else "blockquote_close"
            close_idx = _find_matching_close(tokens, idx, close_type)
            raw_para = _extract_clean_paragraph(tokens, idx, close_idx)
            if raw_para:
                units.append(
                    ParsedUnit(
                        unit_index=len(units),
                        text=raw_para,
                        block_type=BlockType.PARAGRAPH.value,
                        heading_path=current_path,
                    )
                )
            idx = close_idx + 1
            continue

        if tok.type == "html_block":
            raw_html = tok.content.strip()
            is_comment = raw_html.startswith(_COMMENT_PREFIX) and raw_html.endswith(_COMMENT_SUFFIX)
            if raw_html and not is_comment:
                units.append(
                    ParsedUnit(
                        unit_index=len(units),
                        text=raw_html,
                        block_type=BlockType.PARAGRAPH.value,
                        heading_path=current_path,
                    )
                )
            idx += 1
            continue

        idx += 1

    return units


def assign_boundary_labels(
    units: Sequence[ParsedUnit],
    *,
    drop_heading_prob: float = 0.0,
    rng: random.Random | None = None,
) -> list[tuple[ParsedUnit, BoundaryLabel, bool]]:
    """Assign binary labels (``0`` continue, ``1`` new chunk) with heading-drop augmentation.

    When a heading that marked a section boundary (original index ``> 0``) is dropped with
    probability ``drop_heading_prob``, the pending boundary ``1`` is preserved and attached to
    the next surviving unit unless that surviving unit becomes index ``0`` of the document.
    """
    if not 0.0 <= drop_heading_prob <= 1.0:
        raise ValueError(
            f"drop_heading_prob must be within [0.0, 1.0], got {drop_heading_prob!r}."
        )

    active_rng = rng if rng is not None else random.Random(0)
    results: list[tuple[ParsedUnit, BoundaryLabel, bool]] = []
    pending_boundary = False

    for orig_idx, unit in enumerate(units):
        is_heading = unit.block_type == BlockType.HEADING.value
        raw_boundary = orig_idx > 0 and is_heading

        if is_heading and drop_heading_prob > 0.0 and active_rng.random() < drop_heading_prob:
            if raw_boundary:
                pending_boundary = True
            continue

        if not results:
            label: BoundaryLabel = 0
            heading_dropped_before = False
            pending_boundary = False
        elif raw_boundary:
            label = 1
            heading_dropped_before = pending_boundary
            pending_boundary = False
        elif pending_boundary:
            label = 1
            heading_dropped_before = True
            pending_boundary = False
        else:
            label = 0
            heading_dropped_before = False

        results.append((unit, label, heading_dropped_before))

    return results


def build_document_records(
    doc_id: str,
    text: str,
    *,
    drop_heading_prob: float = 0.5,
    rng: random.Random | None = None,
) -> list[DatasetRecord]:
    """Parse a single Markdown document and convert it into aligned ``DatasetRecord`` items."""
    units = parse_markdown_units(text)
    labeled = assign_boundary_labels(
        units,
        drop_heading_prob=drop_heading_prob,
        rng=rng,
    )

    records: list[DatasetRecord] = []
    for new_index, (unit, label, heading_dropped_before) in enumerate(labeled):
        records.append(
            DatasetRecord(
                doc_id=doc_id,
                unit_index=new_index,
                text=unit.text,
                block_type=unit.block_type,
                heading_path=list(unit.heading_path),
                heading_level=unit.heading_level,
                language=unit.language,
                label=label,
                heading_dropped_before=heading_dropped_before,
            )
        )
    return records


def _validate_split_ratios(train_ratio: float, val_ratio: float, test_ratio: float) -> None:
    """Validate that split ratios are non-negative and sum to 1.0."""
    for name, value in (
        ("train_ratio", train_ratio),
        ("val_ratio", val_ratio),
        ("test_ratio", test_ratio),
    ):
        if value < 0.0 or value > 1.0:
            raise ValueError(f"{name} must be within [0.0, 1.0], got {value!r}.")

    total = train_ratio + val_ratio + test_ratio
    if abs(total - 1.0) > 1e-6:
        raise ValueError(
            f"Split ratios must sum to 1.0, got {total:.6f} "
            f"({train_ratio}, {val_ratio}, {test_ratio})."
        )


def _compute_split_counts(
    total_docs: int,
    train_ratio: float,
    val_ratio: float,
    test_ratio: float,
) -> tuple[int, int, int]:
    """Compute non-overlapping document counts for train, val, and test splits."""
    if total_docs == 0:
        return (0, 0, 0)
    if total_docs == 1:
        if train_ratio > 0.0:
            return (1, 0, 0)
        if val_ratio > 0.0:
            return (0, 1, 0)
        return (0, 0, 1)
    if total_docs == 2:
        if train_ratio > 0.0 and val_ratio > 0.0:
            return (1, 1, 0)
        if train_ratio > 0.0 and test_ratio > 0.0:
            return (1, 0, 1)
        if val_ratio > 0.0 and test_ratio > 0.0:
            return (0, 1, 1)
        return (2, 0, 0) if train_ratio > 0.0 else (0, 2, 0)

    n_val = max(1, round(total_docs * val_ratio)) if val_ratio > 0.0 else 0
    n_test = max(1, round(total_docs * test_ratio)) if test_ratio > 0.0 else 0

    while n_val + n_test >= total_docs and (n_val > 1 or n_test > 1):
        if n_val >= n_test and n_val > 1:
            n_val -= 1
        elif n_test > 1:
            n_test -= 1

    if train_ratio > 0.0 and n_val + n_test >= total_docs:
        if n_test > 0:
            n_test -= 1
        elif n_val > 0:
            n_val -= 1

    n_train = total_docs - n_val - n_test
    return (n_train, n_val, n_test)


def split_document_paths(
    paths: Sequence[Path],
    input_dir: Path,
    *,
    train_ratio: float = 0.8,
    val_ratio: float = 0.1,
    test_ratio: float = 0.1,
    seed: int = 42,
) -> dict[str, list[Path]]:
    """Deterministically shuffle and partition document paths into train/val/test splits."""
    _validate_split_ratios(train_ratio, val_ratio, test_ratio)

    sorted_paths = sorted(
        paths,
        key=lambda p: p.relative_to(input_dir).as_posix(),
    )
    rng = random.Random(seed)
    shuffled = list(sorted_paths)
    rng.shuffle(shuffled)

    n_train, n_val, n_test = _compute_split_counts(
        len(shuffled),
        train_ratio,
        val_ratio,
        test_ratio,
    )

    return {
        "train": shuffled[:n_train],
        "val": shuffled[n_train : n_train + n_val],
        "test": shuffled[n_train + n_val : n_train + n_val + n_test],
    }


def compute_split_stats(split_name: str, records: Sequence[DatasetRecord]) -> SplitStats:
    """Compute document, unit, and positive boundary statistics for one split."""
    num_docs = len({record.doc_id for record in records})
    num_units = len(records)
    num_positive = sum(record.label for record in records)
    positive_ratio = (num_positive / num_units) if num_units > 0 else 0.0
    return SplitStats(
        split=split_name,
        num_docs=num_docs,
        num_units=num_units,
        num_positive=num_positive,
        positive_ratio=positive_ratio,
    )


def compute_dataset_stats(
    records_by_split: Mapping[str, Sequence[DatasetRecord]],
) -> DatasetStats:
    """Compute per-split and overall dataset statistics."""
    splits: dict[str, SplitStats] = {
        split: compute_split_stats(split, records_by_split.get(split, ()))
        for split in SPLIT_NAMES
    }
    total_docs = sum(stat.num_docs for stat in splits.values())
    total_units = sum(stat.num_units for stat in splits.values())
    total_positive = sum(stat.num_positive for stat in splits.values())
    positive_ratio = (total_positive / total_units) if total_units > 0 else 0.0
    return DatasetStats(
        splits=splits,
        total_docs=total_docs,
        total_units=total_units,
        total_positive=total_positive,
        positive_ratio=positive_ratio,
    )


def format_stats_report(stats: DatasetStats) -> str:
    """Format dataset statistics as a readable multi-line table."""
    lines = [
        "Dataset Statistics:",
        f"{'Split':<10} {'Docs':>8} {'Units':>10} {'Boundaries':>12} {'Pos Ratio':>11}",
        "-" * 55,
    ]
    for split in SPLIT_NAMES:
        stat = stats.splits[split]
        lines.append(
            f"{stat.split:<10} {stat.num_docs:>8} {stat.num_units:>10} "
            f"{stat.num_positive:>12} {stat.positive_ratio:>10.2%}"
        )
    lines.append("-" * 55)
    lines.append(
        f"{'overall':<10} {stats.total_docs:>8} {stats.total_units:>10} "
        f"{stats.total_positive:>12} {stats.positive_ratio:>10.2%}"
    )
    return "\n".join(lines)


def write_jsonl(path: Path, records: Sequence[DatasetRecord]) -> None:
    """Write ``records`` to ``path`` in UTF-8 JSON Lines format."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for record in records:
            handle.write(record.to_json_line())
            handle.write("\n")


def discover_markdown_files(input_dir: Path) -> list[Path]:
    """Recursively discover ``.md`` files under ``input_dir`` in deterministic POSIX order."""
    if not input_dir.exists():
        raise FileNotFoundError(f"Input directory does not exist: {input_dir}")
    if not input_dir.is_dir():
        raise NotADirectoryError(f"Input path is not a directory: {input_dir}")

    md_files = [
        path
        for path in input_dir.rglob("*")
        if path.is_file() and path.suffix.lower() == ".md"
    ]
    return sorted(md_files, key=lambda p: p.relative_to(input_dir).as_posix())


def build_dataset(
    input_dir: Path,
    output_dir: Path,
    *,
    drop_heading_prob: float = 0.5,
    seed: int = 42,
    train_ratio: float = 0.8,
    val_ratio: float = 0.1,
    test_ratio: float = 0.1,
) -> DatasetStats:
    """Build ``train.jsonl``, ``val.jsonl``, and ``test.jsonl`` from local Markdown files."""
    if not 0.0 <= drop_heading_prob <= 1.0:
        raise ValueError(
            f"drop_heading_prob must be within [0.0, 1.0], got {drop_heading_prob!r}."
        )
    _validate_split_ratios(train_ratio, val_ratio, test_ratio)

    md_files = discover_markdown_files(input_dir)
    if not md_files:
        raise ValueError(f"No Markdown (.md) files found in {input_dir}")

    split_paths = split_document_paths(
        md_files,
        input_dir,
        train_ratio=train_ratio,
        val_ratio=val_ratio,
        test_ratio=test_ratio,
        seed=seed,
    )

    output_dir.mkdir(parents=True, exist_ok=True)
    records_by_split: dict[str, list[DatasetRecord]] = {split: [] for split in SPLIT_NAMES}

    for split in SPLIT_NAMES:
        for path in split_paths[split]:
            doc_id = path.relative_to(input_dir).as_posix()
            text = path.read_text(encoding="utf-8")
            doc_rng = random.Random(f"{seed}:{doc_id}")
            doc_records = build_document_records(
                doc_id=doc_id,
                text=text,
                drop_heading_prob=drop_heading_prob,
                rng=doc_rng,
            )
            records_by_split[split].extend(doc_records)

        write_jsonl(output_dir / f"{split}.jsonl", records_by_split[split])

    return compute_dataset_stats(records_by_split)


def build_arg_parser() -> argparse.ArgumentParser:
    """Construct the CLI argument parser for dataset generation."""
    parser = argparse.ArgumentParser(
        description=(
            "Build train/val/test JSONL datasets from local Markdown (.md) documents "
            "for unit-level semantic boundary classification."
        )
    )
    parser.add_argument(
        "--input-dir",
        type=Path,
        required=True,
        help="Directory containing local Markdown (.md) documents (searched recursively).",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        required=True,
        help="Output directory where train.jsonl, val.jsonl, and test.jsonl will be written.",
    )
    parser.add_argument(
        "--drop-heading-prob",
        type=float,
        default=0.5,
        help="Probability of dropping each heading unit during augmentation (default: 0.5).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for deterministic splitting and heading-drop augmentation (default: 42).",
    )
    parser.add_argument(
        "--train-ratio",
        type=float,
        default=0.8,
        help="Fraction of documents assigned to train.jsonl (default: 0.8).",
    )
    parser.add_argument(
        "--val-ratio",
        type=float,
        default=0.1,
        help="Fraction of documents assigned to val.jsonl (default: 0.1).",
    )
    parser.add_argument(
        "--test-ratio",
        type=float,
        default=0.1,
        help="Fraction of documents assigned to test.jsonl (default: 0.1).",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint for building the boundary detection dataset."""
    parser = build_arg_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)

    stats = build_dataset(
        input_dir=args.input_dir,
        output_dir=args.output_dir,
        drop_heading_prob=args.drop_heading_prob,
        seed=args.seed,
        train_ratio=args.train_ratio,
        val_ratio=args.val_ratio,
        test_ratio=args.test_ratio,
    )
    print(format_stats_report(stats))
    return 0


if __name__ == "__main__":
    sys.exit(main())
