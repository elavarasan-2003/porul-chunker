"""Unit tests for training/publish_hf.py vocab extraction and bundle validation."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from training.publish_hf import (  # noqa: E402
    extract_vocab_txt,
    main,
    publish_bundle,
    validate_model_bundle,
)


def _create_valid_bundle(bundle_dir: Path) -> None:
    bundle_dir.mkdir(parents=True, exist_ok=True)
    (bundle_dir / "model_int8.onnx").write_bytes(b"int8-onnx-bytes")
    (bundle_dir / "model.onnx").write_bytes(b"fp32-onnx-bytes")
    (bundle_dir / "config.json").write_text(
        json.dumps(
            {
                "model_type": "bert",
                "architectures": ["BertForTokenClassification"],
                "num_labels": 2,
                "id2label": {"0": "CONTINUE", "1": "BOUNDARY"},
                "label2id": {"CONTINUE": 0, "BOUNDARY": 1},
                "base_model": "BAAI/bge-small-en-v1.5",
                "optimal_threshold": 0.65,
                "optimal_threshold_int8": 0.55,
                "max_seq_len": 512,
            }
        ),
        encoding="utf-8",
    )
    (bundle_dir / "porul_config.json").write_text(
        json.dumps(
            {
                "model_name": "BAAI/bge-small-en-v1.5",
                "optimal_threshold": 0.65,
                "optimal_threshold_int8": 0.55,
                "max_seq_len": 512,
                "pad_token_id": 0,
                "cls_token_id": 2,
                "sep_token_id": 3,
            }
        ),
        encoding="utf-8",
    )
    (bundle_dir / "tokenizer_config.json").write_text("{}", encoding="utf-8")
    # Intentionally unsorted vocab keys to verify strict 0..N-1 ordering on extraction.
    (bundle_dir / "tokenizer.json").write_text(
        json.dumps(
            {
                "model": {
                    "type": "WordPiece",
                    "vocab": {
                        "world": 5,
                        "[SEP]": 3,
                        "[PAD]": 0,
                        "hello": 4,
                        "[CLS]": 2,
                        "[UNK]": 1,
                    },
                }
            }
        ),
        encoding="utf-8",
    )
    (bundle_dir / "README.md").write_text(
        "---\n"
        "license: apache-2.0\n"
        "language:\n"
        "  - en\n"
        "base_model: BAAI/bge-small-en-v1.5\n"
        "library_name: onnx\n"
        "pipeline_tag: token-classification\n"
        "tags:\n"
        "  - rag\n"
        "  - onnx\n"
        "---\n\n"
        "# Model Card\n",
        encoding="utf-8",
    )


def test_extract_vocab_txt_sorts_strictly_by_token_id(tmp_path: Path) -> None:
    bundle_dir = tmp_path / "bundle"
    _create_valid_bundle(bundle_dir)

    count = extract_vocab_txt(bundle_dir / "tokenizer.json")
    assert count == 6

    lines = (bundle_dir / "vocab.txt").read_text(encoding="utf-8").splitlines()
    assert lines == ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "hello", "world"]

    # Duplicate or non-contiguous IDs fail loudly.
    bad_dup = tmp_path / "dup_tok.json"
    bad_dup.write_text(
        json.dumps({"model": {"vocab": {"a": 0, "b": 0}}}),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="Duplicate token ID"):
        extract_vocab_txt(bad_dup)

    bad_gap = tmp_path / "gap_tok.json"
    bad_gap.write_text(
        json.dumps({"model": {"vocab": {"a": 0, "b": 2}}}),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="Non-contiguous"):
        extract_vocab_txt(bad_gap)


def test_dry_run_validation_passes_and_fails_on_missing_or_corrupt_files(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    bundle_dir = tmp_path / "bundle"
    _create_valid_bundle(bundle_dir)

    # Missing vocab.txt fails before any upload.
    with pytest.raises(FileNotFoundError, match=r"vocab\.txt"):
        validate_model_bundle(bundle_dir)

    # Extract vocab.txt and block huggingface_hub to prove --dry-run makes zero network calls.
    extract_vocab_txt(bundle_dir / "tokenizer.json", bundle_dir / "vocab.txt")
    monkeypatch.setitem(sys.modules, "huggingface_hub", None)

    exit_code = main(
        [
            "--model-dir",
            str(bundle_dir),
            "--repo-id",
            "preview/porul-chunker-v0.1",
            "--dry-run",
        ]
    )
    assert exit_code == 0
    out = capsys.readouterr().out
    assert "preview/porul-chunker-v0.1" in out
    assert "Verified vocab.txt tokens: 6" in out
    assert "Dry run complete" in out

    # Mismatched vocab.txt count fails validation.
    (bundle_dir / "vocab.txt").write_text("[PAD]\n[UNK]\n", encoding="utf-8")
    with pytest.raises(ValueError, match="does not match"):
        validate_model_bundle(bundle_dir)

    # Restore vocab.txt, test missing config.json, and break README frontmatter.
    extract_vocab_txt(bundle_dir / "tokenizer.json", bundle_dir / "vocab.txt")
    cfg_backup = (bundle_dir / "config.json").read_text(encoding="utf-8")
    (bundle_dir / "config.json").unlink()
    with pytest.raises(FileNotFoundError, match=r"config\.json"):
        validate_model_bundle(bundle_dir)
    (bundle_dir / "config.json").write_text(cfg_backup, encoding="utf-8")

    (bundle_dir / "README.md").write_text("# Missing Frontmatter\n", encoding="utf-8")
    with pytest.raises(ValueError, match="YAML frontmatter"):
        validate_model_bundle(bundle_dir)


def test_publish_bundle_invokes_hf_api_when_not_dry_run(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    bundle_dir = tmp_path / "bundle"
    _create_valid_bundle(bundle_dir)
    extract_vocab_txt(bundle_dir / "tokenizer.json", bundle_dir / "vocab.txt")

    calls: list[tuple[str, dict[str, Any]]] = []
    fake_hf = ModuleType("huggingface_hub")

    class _FakeHfApi:
        def create_repo(self, **kwargs: Any) -> None:
            calls.append(("create_repo", kwargs))

        def upload_folder(self, **kwargs: Any) -> None:
            calls.append(("upload_folder", kwargs))

    fake_hf.HfApi = _FakeHfApi  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "huggingface_hub", fake_hf)

    report = publish_bundle(
        model_dir=bundle_dir,
        repo_id="elavarasan-2003/porul-chunker-v0.1",
        private=True,
        dry_run=False,
    )
    assert report.vocab_size == 6
    assert calls[0] == (
        "create_repo",
        {
            "repo_id": "elavarasan-2003/porul-chunker-v0.1",
            "repo_type": "model",
            "private": True,
            "exist_ok": True,
        },
    )
    assert calls[1] == (
        "upload_folder",
        {
            "folder_path": str(bundle_dir),
            "repo_id": "elavarasan-2003/porul-chunker-v0.1",
            "repo_type": "model",
            "commit_message": "Upload PorulChunker ONNX boundary detector bundle",
        },
    )
