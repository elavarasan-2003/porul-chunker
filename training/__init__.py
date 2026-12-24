"""Training data generation utilities for PorulChunker boundary detection."""

from training.build_dataset import (
    DatasetRecord,
    DatasetStats,
    ParsedUnit,
    SplitStats,
    assign_boundary_labels,
    build_arg_parser,
    build_dataset,
    build_document_records,
    compute_dataset_stats,
    compute_split_stats,
    format_stats_report,
    main,
    parse_markdown_units,
    split_document_paths,
    strip_yaml_frontmatter,
    write_jsonl,
)

__all__ = [
    "DatasetRecord",
    "DatasetStats",
    "ParsedUnit",
    "SplitStats",
    "assign_boundary_labels",
    "build_arg_parser",
    "build_dataset",
    "build_document_records",
    "compute_dataset_stats",
    "compute_split_stats",
    "format_stats_report",
    "main",
    "parse_markdown_units",
    "split_document_paths",
    "strip_yaml_frontmatter",
    "write_jsonl",
]

