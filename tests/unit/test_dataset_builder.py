"""Unit tests for training/build_dataset.py dataset builder and augmentation pipeline."""

from __future__ import annotations

import json
import random
import sys
from pathlib import Path
from typing import Any

import pytest

from porul_chunker.core.models import BlockType

_REPO_ROOT = str(Path(__file__).resolve().parents[2])
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from training.build_dataset import (  # noqa: E402
    DatasetRecord,
    assign_boundary_labels,
    build_dataset,
    build_document_records,
    compute_dataset_stats,
    format_stats_report,
    main,
    parse_markdown_units,
    strip_yaml_frontmatter,
)


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    lines = [line for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    return [json.loads(line) for line in lines]


def _make_sample_doc(index: int) -> str:
    return (
        "---\n"
        f"title: Document {index}\n"
        "author: test\n"
        "---\n\n"
        f"# Document {index}\n\n"
        f"Intro paragraph for document {index}.\n\n"
        "## Architecture\n\n"
        f"Architecture details for document {index}.\n\n"
        "```python\n"
        "# Comment inside code should not be a heading\n"
        "def run() -> int:\n"
        f"    return {index}\n"
        "```\n\n"
        "## Metrics\n\n"
        "| Metric | Value |\n"
        "| :--- | ---: |\n"
        f"| docs | {index} |\n"
        "| pass | true |\n\n"
        "- first item\n"
        "- second item\n"
    )


def test_strip_yaml_frontmatter_handles_frontmatter_and_thematic_break() -> None:
    with_fm = "---\ntitle: Hello\ntags: [a, b]\n---\n\n# Heading\nBody\n"
    assert strip_yaml_frontmatter(with_fm) == "# Heading\nBody\n"

    with_hr = "---\n\n# Heading\n"
    assert strip_yaml_frontmatter(with_hr) == "---\n\n# Heading\n"


def test_parse_preserves_atomic_fenced_code_and_tables() -> None:
    md = (
        "# Code and Tables\n\n"
        "```python\n"
        "# fake heading inside backticks\n\n"
        "| fake | table |\n"
        "| --- | --- |\n"
        "x = 1\n"
        "```\n\n"
        "~~~bash\n"
        "# fake heading inside tildes\n"
        "echo 'hello'\n"
        "~~~\n\n"
        "## Summary Table\n\n"
        "| Name | Role | Score |\n"
        "| --- | --- | --- |\n"
        "| Alice | Eng | 10 |\n"
        "| Bob | ML | 20 |\n"
        "| Cara | Ops | 30 |\n"
    )

    units = parse_markdown_units(md)
    assert [u.block_type for u in units] == [
        BlockType.HEADING.value,
        BlockType.CODE.value,
        BlockType.CODE.value,
        BlockType.HEADING.value,
        BlockType.TABLE.value,
    ]

    py_code = units[1]
    assert py_code.language == "python"
    assert "# fake heading inside backticks" in py_code.text
    assert "| fake | table |" in py_code.text
    assert py_code.text.startswith("```python")
    assert py_code.text.endswith("```")
    assert py_code.heading_path == ("Code and Tables",)

    bash_code = units[2]
    assert bash_code.language == "bash"
    assert bash_code.text.startswith("~~~bash")
    assert bash_code.text.endswith("~~~")

    table_unit = units[4]
    assert table_unit.heading_path == ("Code and Tables", "Summary Table")
    assert table_unit.text.count("\n") == 4
    assert "| Alice | Eng | 10 |" in table_unit.text
    assert "| Cara | Ops | 30 |" in table_unit.text


def test_label_alignment_without_heading_drop() -> None:
    md = (
        "# Overview\n\n"
        "First paragraph.\n\n"
        "Second paragraph.\n\n"
        "## Details\n\n"
        "Details paragraph.\n\n"
        "### Deep Dive\n\n"
        "- item a\n"
        "- item b\n"
    )

    records = build_document_records(
        "guide.md",
        md,
        drop_heading_prob=0.0,
        rng=random.Random(42),
    )

    assert [r.unit_index for r in records] == list(range(len(records)))
    assert [(r.block_type, r.label, r.heading_path) for r in records] == [
        ("heading", 0, ["Overview"]),
        ("paragraph", 0, ["Overview"]),
        ("paragraph", 0, ["Overview"]),
        ("heading", 1, ["Overview", "Details"]),
        ("paragraph", 0, ["Overview", "Details"]),
        ("heading", 1, ["Overview", "Details", "Deep Dive"]),
        ("list", 0, ["Overview", "Details", "Deep Dive"]),
    ]
    assert all(not r.heading_dropped_before for r in records)


def test_heading_drop_preserves_boundary_on_following_unit() -> None:
    md = (
        "# Title\n\n"
        "Intro paragraph.\n\n"
        "## Section Two\n\n"
        "Section two body.\n\n"
        "Continuation paragraph.\n\n"
        "## Section Three\n\n"
        "### Subsection Three A\n\n"
        "| k | v |\n"
        "| - | - |\n"
        "| 1 | 2 |\n"
    )

    # Drop ALL headings (prob=1.0): index 0 becomes "Intro paragraph." with label=0,
    # while "Section two body." and the table preserve label=1 from dropped sections.
    all_dropped = build_document_records(
        "doc.md",
        md,
        drop_heading_prob=1.0,
        rng=random.Random(7),
    )
    assert all(r.block_type != "heading" for r in all_dropped)
    assert [r.unit_index for r in all_dropped] == [0, 1, 2, 3]
    assert [(r.text.splitlines()[0], r.label, r.heading_dropped_before) for r in all_dropped] == [
        ("Intro paragraph.", 0, False),
        ("Section two body.", 1, True),
        ("Continuation paragraph.", 0, False),
        ("| k | v |", 1, True),
    ]


def test_fifty_percent_heading_drop_statistical_behavior() -> None:
    # Build a document with 200 distinct sections, each having a heading + body paragraph.
    sections = ["# Section 0\n\nBody 0.\n"]
    sections.extend(f"## Section {i}\n\nBody {i}.\n" for i in range(1, 200))
    large_doc = "\n".join(sections)

    records = build_document_records(
        "large.md",
        large_doc,
        drop_heading_prob=0.5,
        rng=random.Random(42),
    )

    remaining_headings = sum(1 for r in records if r.block_type == "heading")
    # With 200 headings at p=0.5, binomial std is ~7.07; [65, 135] is >4.9 sigma.
    assert 65 <= remaining_headings <= 135

    # Every section transition after Section 0 still produces exactly one label=1 boundary.
    total_boundaries = sum(int(r.label) for r in records)
    assert total_boundaries == 199
    assert records[0].label == 0

    # Any non-heading unit with label=1 must have heading_dropped_before=True.
    for record in records:
        if record.label == 1 and record.block_type != "heading":
            assert record.heading_dropped_before is True


def test_assign_boundary_labels_handles_leading_paragraph_and_trailing_heading() -> None:
    units = parse_markdown_units("Lead text.\n\n## Middle\n\nMiddle body.\n\n## Trailing\n")
    labeled = assign_boundary_labels(units, drop_heading_prob=1.0, rng=random.Random(1))
    assert [(u.text, label, dropped) for u, label, dropped in labeled] == [
        ("Lead text.", 0, False),
        ("Middle body.", 1, True),
    ]


def test_build_dataset_deterministic_seed_and_zero_doc_leakage(tmp_path: Path) -> None:
    docs_dir = tmp_path / "docs"
    nested_dir = docs_dir / "nested"
    nested_dir.mkdir(parents=True)

    num_docs = 20
    for idx in range(num_docs):
        target_dir = nested_dir if idx % 3 == 0 else docs_dir
        (target_dir / f"doc_{idx:02d}.md").write_text(_make_sample_doc(idx), encoding="utf-8")

    # Non-markdown file must be ignored.
    (docs_dir / "notes.txt").write_text("ignore me", encoding="utf-8")

    out_a = tmp_path / "out_a"
    out_b = tmp_path / "out_b"
    out_other_seed = tmp_path / "out_other"

    stats_a = build_dataset(docs_dir, out_a, drop_heading_prob=0.5, seed=42)
    stats_b = build_dataset(docs_dir, out_b, drop_heading_prob=0.5, seed=42)
    build_dataset(docs_dir, out_other_seed, drop_heading_prob=0.5, seed=99)

    for split_file in ("train.jsonl", "val.jsonl", "test.jsonl"):
        assert (out_a / split_file).read_text(encoding="utf-8") == (
            out_b / split_file
        ).read_text(encoding="utf-8")

    train_a_docs = {row["doc_id"] for row in _read_jsonl(out_a / "train.jsonl")}
    val_a_docs = {row["doc_id"] for row in _read_jsonl(out_a / "val.jsonl")}
    test_a_docs = {row["doc_id"] for row in _read_jsonl(out_a / "test.jsonl")}

    # Zero document leakage across splits.
    assert train_a_docs.isdisjoint(val_a_docs)
    assert train_a_docs.isdisjoint(test_a_docs)
    assert val_a_docs.isdisjoint(test_a_docs)

    all_split_docs = train_a_docs | val_a_docs | test_a_docs
    assert len(all_split_docs) == num_docs
    assert "nested/doc_00.md" in all_split_docs

    # Different seed changes the split assignment.
    train_other_docs = {row["doc_id"] for row in _read_jsonl(out_other_seed / "train.jsonl")}
    assert train_a_docs != train_other_docs

    assert stats_a == stats_b
    assert stats_a.total_docs == num_docs
    assert stats_a.splits["train"].num_docs == 16
    assert stats_a.splits["val"].num_docs == 2
    assert stats_a.splits["test"].num_docs == 2

    # Validate per-doc invariants on serialized JSONL rows.
    for split_file in ("train.jsonl", "val.jsonl", "test.jsonl"):
        rows = _read_jsonl(out_a / split_file)
        by_doc: dict[str, list[dict[str, Any]]] = {}
        for row in rows:
            by_doc.setdefault(row["doc_id"], []).append(row)
        for doc_rows in by_doc.values():
            assert [r["unit_index"] for r in doc_rows] == list(range(len(doc_rows)))
            assert doc_rows[0]["label"] == 0
            assert all(r["label"] in (0, 1) for r in doc_rows)


def test_cli_main_prints_stats_and_writes_splits(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    docs_dir = tmp_path / "docs"
    docs_dir.mkdir()
    for idx in range(5):
        (docs_dir / f"d{idx}.md").write_text(_make_sample_doc(idx), encoding="utf-8")

    out_dir = tmp_path / "dataset"
    exit_code = main(
        [
            "--input-dir",
            str(docs_dir),
            "--output-dir",
            str(out_dir),
            "--drop-heading-prob",
            "0.5",
            "--seed",
            "42",
        ]
    )

    assert exit_code == 0
    captured = capsys.readouterr()
    assert "Dataset Statistics:" in captured.out
    assert "train" in captured.out
    assert "val" in captured.out
    assert "test" in captured.out
    assert "overall" in captured.out

    assert (out_dir / "train.jsonl").exists()
    assert (out_dir / "val.jsonl").exists()
    assert (out_dir / "test.jsonl").exists()


def test_validation_errors_and_stats_formatting(tmp_path: Path) -> None:
    empty_dir = tmp_path / "empty"
    empty_dir.mkdir()
    out_dir = tmp_path / "out"

    with pytest.raises(ValueError, match="No Markdown"):
        build_dataset(empty_dir, out_dir)

    with pytest.raises(FileNotFoundError):
        build_dataset(tmp_path / "missing", out_dir)

    with pytest.raises(ValueError, match="drop_heading_prob"):
        build_dataset(empty_dir, out_dir, drop_heading_prob=1.5)

    with pytest.raises(ValueError, match=r"sum to 1\.0"):
        build_dataset(
            empty_dir,
            out_dir,
            train_ratio=0.5,
            val_ratio=0.2,
            test_ratio=0.1,
        )

    rec = DatasetRecord(
        doc_id="a.md",
        unit_index=0,
        text="A",
        block_type="heading",
        heading_path=["A"],
        heading_level=1,
        language=None,
        label=0,
    )
    assert json.loads(rec.to_json_line())["doc_id"] == "a.md"
    stats = compute_dataset_stats({"train": [rec], "val": [], "test": []})
    assert "0.00%" in format_stats_report(stats)


def test_clean_headings_inline_spacing_and_directive_stripping() -> None:
    md = (
        "# JSON with `bytes` { #json-with-bytes }\n\n"
        "You can declare a model with`bytes`fields and use`val_json_bytes`in config.\n\n"
        "{* ../../docs_src/json_base64_bytes/tutorial001.py ln[1:9] hl[9] *}\n\n"
        "## Base64 vs [Files](../files.md)here { #base64-vs-files }\n\n"
        "Check the`/docs`where field`data`lives and see[Guide](guide.md)now.\n\n"
        ":::code language=\"csharp\" source=\"./Snippet.cs\" id=\"Main\":::\n\n"
        "[!INCLUDE [Prerequisites](~/includes/prereq.md)]\n\n"
        ":::zone target=\"chromeless\"\n"
        "Keep content inside zone.\n"
        ":::zone-end\n\n"
        "```markdown\n"
        "{* keep inside code fence *}\n"
        ":::code keep=\"true\":::\n"
        "```\n"
    )

    records = build_document_records("clean.md", md, drop_heading_prob=0.0, rng=random.Random(42))

    assert [(r.block_type, r.label, r.text) for r in records] == [
        ("heading", 0, "JSON with bytes"),
        (
            "paragraph",
            0,
            "You can declare a model with bytes fields and use val_json_bytes in config.",
        ),
        ("heading", 1, "Base64 vs Files here"),
        ("paragraph", 0, "Check the /docs where field data lives and see Guide now."),
        ("paragraph", 0, "Keep content inside zone."),
        (
            "code",
            0,
            "```markdown\n{* keep inside code fence *}\n:::code keep=\"true\":::\n```",
        ),
    ]
    assert records[2].heading_path == ["JSON with bytes", "Base64 vs Files here"]
    assert all(not r.text.startswith("#") for r in records if r.block_type == "heading")
    assert all(
        "{*" not in r.text and ":::code" not in r.text
        for r in records
        if r.block_type != "code"
    )
