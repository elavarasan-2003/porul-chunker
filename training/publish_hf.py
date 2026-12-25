"""Prepare, validate, and publish a PorulChunker ONNX bundle to Hugging Face Hub."""

from __future__ import annotations

import argparse
import importlib
import json
import re
import sys
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

REQUIRED_BUNDLE_FILES: tuple[str, ...] = (
    "config.json",
    "model_int8.onnx",
    "model.onnx",
    "porul_config.json",
    "tokenizer.json",
    "tokenizer_config.json",
    "vocab.txt",
    "README.md",
)

REQUIRED_FRONTMATTER_KEYS: tuple[str, ...] = (
    "license",
    "language",
    "base_model",
    "library_name",
    "pipeline_tag",
    "tags",
)

_FRONTMATTER_RE = re.compile(r"\A---\r?\n(.*?)\r?\n---(?:\r?\n|\Z)", re.DOTALL)


@dataclass(frozen=True)
class BundleFileEntry:
    """Validated file entry inside an upload-ready model directory."""

    relative_path: str
    size_bytes: int


@dataclass(frozen=True)
class BundleValidationReport:
    """Summary of a validated model bundle prior to Hugging Face upload."""

    model_dir: Path
    vocab_size: int
    files: tuple[BundleFileEntry, ...]

    @property
    def total_bytes(self) -> int:
        """Total byte size across all bundle files."""
        return sum(entry.size_bytes for entry in self.files)


def extract_vocab_txt(
    tokenizer_json_path: Path,
    vocab_txt_path: Path | None = None,
) -> int:
    """Extract sorted ``vocab.txt`` (ID ``0..N-1``) from a Hugging Face ``tokenizer.json``.

    Returns the exact number of vocabulary entries written.
    """
    if not tokenizer_json_path.is_file():
        raise FileNotFoundError(f"Tokenizer file not found: {tokenizer_json_path}")

    raw = json.loads(tokenizer_json_path.read_text(encoding="utf-8"))
    model_section = raw.get("model")
    if not isinstance(model_section, dict):
        raise ValueError(f"Missing 'model' object in {tokenizer_json_path}.")

    vocab = model_section.get("vocab")
    if not isinstance(vocab, dict) or not vocab:
        raise ValueError(f"Missing or empty 'model.vocab' mapping in {tokenizer_json_path}.")

    id_to_token: dict[int, str] = {}
    for token_str, raw_id in vocab.items():
        tok_id = int(raw_id)
        if tok_id in id_to_token:
            raise ValueError(
                f"Duplicate token ID {tok_id} in {tokenizer_json_path}: "
                f"{id_to_token[tok_id]!r} vs {token_str!r}."
            )
        id_to_token[tok_id] = str(token_str)

    for added in raw.get("added_tokens", []):
        if isinstance(added, dict) and "id" in added and "content" in added:
            tok_id = int(added["id"])
            content = str(added["content"])
            if tok_id in id_to_token and id_to_token[tok_id] != content:
                raise ValueError(
                    f"Conflicting added_token at ID {tok_id}: "
                    f"{id_to_token[tok_id]!r} vs {content!r}."
                )
            id_to_token.setdefault(tok_id, content)

    expected_count = len(id_to_token)
    ordered_tokens: list[str] = []
    for idx in range(expected_count):
        if idx not in id_to_token:
            raise ValueError(
                f"Non-contiguous vocabulary IDs in {tokenizer_json_path}: missing ID {idx}."
            )
        ordered_tokens.append(id_to_token[idx])

    target_path = (
        vocab_txt_path
        if vocab_txt_path is not None
        else tokenizer_json_path.parent / "vocab.txt"
    )
    target_path.write_text("\n".join(ordered_tokens) + "\n", encoding="utf-8", newline="\n")
    return expected_count


def _parse_frontmatter(readme_text: str) -> dict[str, Any]:
    """Extract and parse YAML frontmatter from ``README.md``."""
    match = _FRONTMATTER_RE.match(readme_text)
    if match is None:
        raise ValueError("README.md is missing valid leading YAML frontmatter ('--- ... ---').")

    yaml_body = match.group(1)
    try:
        yaml_mod = importlib.import_module("yaml")
        parsed = yaml_mod.safe_load(yaml_body)
        if not isinstance(parsed, dict):
            raise ValueError("YAML frontmatter in README.md must be a mapping.")
        return dict(parsed)
    except ImportError:
        parsed_fallback: dict[str, Any] = {}
        current_key: str | None = None
        for raw_line in yaml_body.splitlines():
            stripped = raw_line.strip()
            if not stripped or stripped.startswith("#"):
                continue
            if stripped.startswith("- ") and current_key is not None:
                items = parsed_fallback.setdefault(current_key, [])
                if isinstance(items, list):
                    items.append(stripped[2:].strip())
                continue
            if ":" in raw_line:
                key, value = raw_line.split(":", 1)
                clean_key = key.strip()
                clean_val = value.strip()
                current_key = clean_key
                if clean_val.startswith("[") and clean_val.endswith("]"):
                    inner = clean_val[1:-1].strip()
                    parsed_fallback[clean_key] = (
                        [part.strip() for part in inner.split(",") if part.strip()]
                        if inner
                        else []
                    )
                elif clean_val:
                    parsed_fallback[clean_key] = clean_val
                else:
                    parsed_fallback[clean_key] = []
        return parsed_fallback


def validate_model_bundle(model_dir: Path) -> BundleValidationReport:
    """Validate required files, ``vocab.txt`` parity, and ``README.md`` frontmatter."""
    if not model_dir.is_dir():
        raise FileNotFoundError(f"Model directory does not exist: {model_dir}")

    missing = [
        name
        for name in REQUIRED_BUNDLE_FILES
        if not (model_dir / name).is_file()
    ]
    if missing:
        raise FileNotFoundError(
            f"Missing required model bundle file(s) in {model_dir}: {', '.join(missing)}"
        )

    for name in REQUIRED_BUNDLE_FILES:
        if (model_dir / name).stat().st_size == 0:
            raise ValueError(f"Required model bundle file is empty: {model_dir / name}")

    hf_cfg = json.loads((model_dir / "config.json").read_text(encoding="utf-8"))
    if not isinstance(hf_cfg, dict) or not all(
        key in hf_cfg
        for key in ("model_type", "architectures", "num_labels", "id2label", "label2id")
    ):
        raise ValueError(
            "config.json must contain 'model_type', 'architectures', 'num_labels', "
            "'id2label', and 'label2id'."
        )

    porul_cfg = json.loads((model_dir / "porul_config.json").read_text(encoding="utf-8"))
    if not isinstance(porul_cfg, dict) or "model_name" not in porul_cfg:
        raise ValueError("porul_config.json must be a JSON object containing 'model_name'.")

    tok_json = json.loads((model_dir / "tokenizer.json").read_text(encoding="utf-8"))
    json_vocab = tok_json.get("model", {}).get("vocab", {})
    if not isinstance(json_vocab, dict) or not json_vocab:
        raise ValueError("tokenizer.json is missing a valid 'model.vocab' dictionary.")

    vocab_lines = (model_dir / "vocab.txt").read_text(encoding="utf-8").splitlines()
    if len(vocab_lines) != len(json_vocab):
        raise ValueError(
            f"vocab.txt line count ({len(vocab_lines)}) does not match "
            f"tokenizer.json vocab size ({len(json_vocab)})."
        )

    for special_key, expected_token in (
        ("pad_token_id", "[PAD]"),
        ("cls_token_id", "[CLS]"),
        ("sep_token_id", "[SEP]"),
    ):
        if special_key in porul_cfg:
            tok_id = int(porul_cfg[special_key])
            if not (0 <= tok_id < len(vocab_lines)) or vocab_lines[tok_id] != expected_token:
                raise ValueError(
                    f"vocab.txt entry at {special_key}={tok_id} is "
                    f"{vocab_lines[tok_id] if 0 <= tok_id < len(vocab_lines) else 'out-of-range'!r}"
                    f", expected {expected_token!r}."
                )

    frontmatter = _parse_frontmatter((model_dir / "README.md").read_text(encoding="utf-8"))
    missing_keys = [key for key in REQUIRED_FRONTMATTER_KEYS if not frontmatter.get(key)]
    if missing_keys:
        raise ValueError(
            f"README.md YAML frontmatter missing required key(s): {', '.join(missing_keys)}"
        )

    entries = tuple(
        BundleFileEntry(
            relative_path=path.relative_to(model_dir).as_posix(),
            size_bytes=path.stat().st_size,
        )
        for path in sorted(model_dir.rglob("*"))
        if path.is_file()
    )
    return BundleValidationReport(
        model_dir=model_dir,
        vocab_size=len(vocab_lines),
        files=entries,
    )


def format_manifest(report: BundleValidationReport, *, repo_id: str) -> str:
    """Format a human-readable upload manifest with file sizes."""
    lines = [
        f"Hugging Face Bundle Manifest -> {repo_id}",
        f"Source directory: {report.model_dir}",
        f"Verified vocab.txt tokens: {report.vocab_size}",
        "-" * 56,
    ]
    for entry in report.files:
        size_mb = entry.size_bytes / (1024.0 * 1024.0)
        lines.append(
            f"  {entry.relative_path:<30} {entry.size_bytes:>12,} B ({size_mb:>6.2f} MB)"
        )
    lines.append("-" * 56)
    total_mb = report.total_bytes / (1024.0 * 1024.0)
    lines.append(
        f"Total ({len(report.files)} files): {report.total_bytes:,} B ({total_mb:.2f} MB)"
    )
    return "\n".join(lines)


def publish_bundle(
    *,
    model_dir: Path,
    repo_id: str,
    private: bool = False,
    dry_run: bool = False,
    extract_vocab: bool = False,
) -> BundleValidationReport:
    """Validate (and optionally publish) a PorulChunker ONNX bundle to Hugging Face Hub."""
    if extract_vocab:
        extract_vocab_txt(model_dir / "tokenizer.json", model_dir / "vocab.txt")

    report = validate_model_bundle(model_dir)
    print(format_manifest(report, repo_id=repo_id))

    if dry_run:
        print("Dry run complete: validation passed, no network calls made.")
        return report

    hf_hub = importlib.import_module("huggingface_hub")
    api = hf_hub.HfApi()
    api.create_repo(repo_id=repo_id, repo_type="model", private=private, exist_ok=True)
    api.upload_folder(
        folder_path=str(model_dir),
        repo_id=repo_id,
        repo_type="model",
        commit_message="Upload PorulChunker ONNX boundary detector bundle",
    )
    print(f"Published bundle to https://huggingface.co/{repo_id}")
    return report


def build_arg_parser() -> argparse.ArgumentParser:
    """Construct CLI argument parser for ``training/publish_hf.py``."""
    parser = argparse.ArgumentParser(
        description="Validate and publish a PorulChunker ONNX bundle to Hugging Face Hub."
    )
    parser.add_argument(
        "--model-dir",
        type=Path,
        default=Path("models/porul-v0.1"),
        help="Path to local ONNX bundle directory (default: models/porul-v0.1).",
    )
    parser.add_argument(
        "--repo-id",
        type=str,
        required=True,
        help="Target Hugging Face model repository ID (e.g. username/porul-chunker-v0.1).",
    )
    parser.add_argument(
        "--private",
        action="store_true",
        help="Create the Hugging Face repository as private if it does not exist.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Validate bundle, vocab.txt, and README.md without making network calls.",
    )
    parser.add_argument(
        "--extract-vocab",
        action="store_true",
        help="Re-extract vocab.txt from tokenizer.json before validation.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint for Hugging Face Hub publication."""
    args = build_arg_parser().parse_args(list(argv) if argv is not None else None)
    publish_bundle(
        model_dir=args.model_dir,
        repo_id=args.repo_id,
        private=args.private,
        dry_run=args.dry_run,
        extract_vocab=args.extract_vocab,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
