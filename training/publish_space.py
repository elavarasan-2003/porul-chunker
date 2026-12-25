"""Validate and publish the Static WASM demo in ``space/`` to Hugging Face Spaces."""

from __future__ import annotations

import argparse
import importlib
import re
import sys
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

DEFAULT_SPACE_REPO_ID = "elavarasant/porul-chunker-demo"
DEFAULT_HF_MODEL_REPO = "elavarasant/porul-chunker-v0.1"

REQUIRED_SPACE_FILES: tuple[str, ...] = (
    "README.md",
    "index.html",
    "styles.css",
    "app.js",
)

REQUIRED_SPACE_FRONTMATTER_KEYS: tuple[str, ...] = (
    "title",
    "emoji",
    "colorFrom",
    "colorTo",
    "sdk",
    "app_file",
    "license",
    "models",
)

_FRONTMATTER_RE = re.compile(r"\A---\r?\n(.*?)\r?\n---(?:\r?\n|\Z)", re.DOTALL)


@dataclass(frozen=True)
class SpaceFileEntry:
    """Validated file entry inside the Hugging Face Static Space directory."""

    relative_path: str
    size_bytes: int


@dataclass(frozen=True)
class SpaceValidationReport:
    """Summary of a validated Static Space directory prior to Hugging Face upload."""

    space_dir: Path
    files: tuple[SpaceFileEntry, ...]

    @property
    def total_bytes(self) -> int:
        """Total byte size across all Space files."""
        return sum(entry.size_bytes for entry in self.files)


def _parse_frontmatter(readme_text: str) -> dict[str, Any]:
    match = _FRONTMATTER_RE.match(readme_text)
    if match is None:
        raise ValueError(
            "space/README.md is missing valid leading YAML frontmatter ('--- ... ---')."
        )

    yaml_body = match.group(1)
    try:
        yaml_mod = importlib.import_module("yaml")
        parsed = yaml_mod.safe_load(yaml_body)
        if not isinstance(parsed, dict):
            raise ValueError("YAML frontmatter in space/README.md must be a mapping.")
        return dict(parsed)
    except ImportError:
        fallback: dict[str, Any] = {}
        current_key: str | None = None
        for raw_line in yaml_body.splitlines():
            stripped = raw_line.strip()
            if not stripped or stripped.startswith("#"):
                continue
            if stripped.startswith("- ") and current_key is not None:
                items = fallback.setdefault(current_key, [])
                if isinstance(items, list):
                    items.append(stripped[2:].strip())
                continue
            if ":" in raw_line:
                key, value = raw_line.split(":", 1)
                clean_key = key.strip()
                clean_val = value.strip()
                current_key = clean_key
                if clean_val.lower() in {"true", "false"}:
                    fallback[clean_key] = clean_val.lower() == "true"
                elif clean_val:
                    fallback[clean_key] = clean_val
                else:
                    fallback[clean_key] = []
        return fallback


def validate_space_bundle(space_dir: Path) -> SpaceValidationReport:
    """Validate Static Space ``README.md``, ``index.html``, ``styles.css``, and ``app.js``."""
    if not space_dir.is_dir():
        raise FileNotFoundError(f"Space directory does not exist: {space_dir}")

    missing = [name for name in REQUIRED_SPACE_FILES if not (space_dir / name).is_file()]
    if missing:
        raise FileNotFoundError(
            f"Missing required Space file(s) in {space_dir}: {', '.join(missing)}"
        )

    for name in REQUIRED_SPACE_FILES:
        if (space_dir / name).stat().st_size == 0:
            raise ValueError(f"Required Space file is empty: {space_dir / name}")

    frontmatter = _parse_frontmatter((space_dir / "README.md").read_text(encoding="utf-8"))
    missing_keys = [
        key for key in REQUIRED_SPACE_FRONTMATTER_KEYS if not frontmatter.get(key)
    ]
    if "pinned" not in frontmatter:
        missing_keys.append("pinned")
    if missing_keys:
        raise ValueError(
            f"space/README.md YAML frontmatter missing required key(s): {', '.join(missing_keys)}"
        )
    if frontmatter.get("sdk") != "static":
        raise ValueError(f"Expected sdk='static', got {frontmatter.get('sdk')!r}.")
    if frontmatter.get("app_file") != "index.html":
        raise ValueError(
            f"Expected app_file='index.html', got {frontmatter.get('app_file')!r}."
        )

    models_val = frontmatter.get("models")
    models_list = [models_val] if isinstance(models_val, str) else list(models_val or [])
    if DEFAULT_HF_MODEL_REPO not in models_list:
        raise ValueError(
            f"space/README.md models frontmatter must include {DEFAULT_HF_MODEL_REPO!r}."
        )

    html_text = (space_dir / "index.html").read_text(encoding="utf-8")
    for required_ref in ("styles.css", "app.js", "onnxruntime-web"):
        if required_ref not in html_text:
            raise ValueError(f"index.html is missing required reference: {required_ref!r}.")

    js_text = (space_dir / "app.js").read_text(encoding="utf-8")
    for required_token in (
        "ort.env.wasm.numThreads = 1",
        "ort.env.wasm.proxy = false",
        "config.json",
        "model_int8.onnx",
        DEFAULT_HF_MODEL_REPO,
    ):
        if required_token not in js_text:
            raise ValueError(f"app.js is missing required runtime setting: {required_token!r}.")

    entries = tuple(
        SpaceFileEntry(
            relative_path=path.relative_to(space_dir).as_posix(),
            size_bytes=path.stat().st_size,
        )
        for path in sorted(space_dir.rglob("*"))
        if path.is_file() and "__pycache__" not in path.parts
    )
    return SpaceValidationReport(space_dir=space_dir, files=entries)


def format_space_manifest(report: SpaceValidationReport, *, repo_id: str) -> str:
    """Format a human-readable upload manifest for the Static Space directory."""
    lines = [
        f"Hugging Face Static Space Manifest -> {repo_id}",
        f"Source directory: {report.space_dir}",
        "-" * 52,
    ]
    for entry in report.files:
        lines.append(f"  {entry.relative_path:<30} {entry.size_bytes:>10,} B")
    lines.append("-" * 52)
    lines.append(f"Total ({len(report.files)} files): {report.total_bytes:,} B")
    return "\n".join(lines)


def publish_space(
    *,
    space_dir: Path,
    repo_id: str,
    private: bool = False,
    dry_run: bool = False,
) -> SpaceValidationReport:
    """Validate (and optionally publish) the Static WASM Space to Hugging Face Hub."""
    report = validate_space_bundle(space_dir)
    print(format_space_manifest(report, repo_id=repo_id))

    if dry_run:
        print("Dry run complete: Static Space validation passed, no network calls made.")
        return report

    hf_hub = importlib.import_module("huggingface_hub")
    api = hf_hub.HfApi()
    api.create_repo(
        repo_id=repo_id,
        repo_type="space",
        space_sdk="static",
        private=private,
        exist_ok=True,
    )
    api.upload_folder(
        folder_path=str(space_dir),
        repo_id=repo_id,
        repo_type="space",
        ignore_patterns=["__pycache__/**", "*.pyc"],
        commit_message="Upload PorulChunker static WASM live demo",
    )
    print(f"Published Static Space to https://huggingface.co/spaces/{repo_id}")
    return report


def build_arg_parser() -> argparse.ArgumentParser:
    """Construct CLI argument parser for ``training/publish_space.py``."""
    parser = argparse.ArgumentParser(
        description="Validate and publish the Static WASM Space in space/ to Hugging Face."
    )
    parser.add_argument(
        "--space-dir",
        type=Path,
        default=Path("space"),
        help="Path to local Space directory (default: space).",
    )
    parser.add_argument(
        "--repo-id",
        type=str,
        default=DEFAULT_SPACE_REPO_ID,
        help=f"Target Hugging Face Space repo ID (default: {DEFAULT_SPACE_REPO_ID}).",
    )
    parser.add_argument(
        "--private",
        action="store_true",
        help="Create the Space as private if it does not exist.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Validate Space files without making network calls.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint for Hugging Face Static Space publication."""
    args = build_arg_parser().parse_args(list(argv) if argv is not None else None)
    publish_space(
        space_dir=args.space_dir,
        repo_id=args.repo_id,
        private=args.private,
        dry_run=args.dry_run,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
