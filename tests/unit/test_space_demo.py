"""Unit tests for the Static WASM Space in space/ and training/publish_space.py."""

from __future__ import annotations

import re
import sys
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from training.publish_space import (  # noqa: E402
    DEFAULT_HF_MODEL_REPO,
    format_space_manifest,
    main,
    publish_space,
    validate_space_bundle,
)

_SPACE_DIR = _REPO_ROOT / "space"


def _create_valid_static_space_dir(space_dir: Path) -> None:
    space_dir.mkdir(parents=True, exist_ok=True)
    (space_dir / "README.md").write_text(
        "---\n"
        "title: PorulChunker Live Demo\n"
        "emoji: ⚡\n"
        "colorFrom: slate\n"
        "colorTo: blue\n"
        "sdk: static\n"
        "app_file: index.html\n"
        "pinned: false\n"
        "license: apache-2.0\n"
        "models:\n"
        "  - elavarasant/porul-chunker-v0.1\n"
        "---\n\n"
        "# Static Demo\n",
        encoding="utf-8",
    )
    (space_dir / "index.html").write_text(
        "<!DOCTYPE html><html><head>"
        '<link rel="stylesheet" href="styles.css" />'
        '<script src="https://cdn.jsdelivr.net/npm/onnxruntime-web@1.20.1/dist/ort.min.js"></script>'
        '</head><body><script src="app.js"></script></body></html>',
        encoding="utf-8",
    )
    (space_dir / "styles.css").write_text("body { background: #f8fafc; }\n", encoding="utf-8")
    (space_dir / "app.js").write_text(
        'const repo = "elavarasant/porul-chunker-v0.1";\n'
        "ort.env.wasm.numThreads = 1;\n"
        "ort.env.wasm.proxy = false;\n"
        'const files = ["config.json", "model_int8.onnx"];\n',
        encoding="utf-8",
    )


def test_real_static_space_bundle_structure_and_frontmatter() -> None:
    report = validate_space_bundle(_SPACE_DIR)
    rel_paths = {entry.relative_path for entry in report.files}

    assert rel_paths == {"README.md", "app.js", "index.html", "styles.css"}
    assert not (_SPACE_DIR / "app.py").exists()
    assert not (_SPACE_DIR / "requirements.txt").exists()
    assert report.total_bytes > 0

    readme_text = (_SPACE_DIR / "README.md").read_text(encoding="utf-8")
    assert "sdk: static" in readme_text
    assert "app_file: index.html" in readme_text
    assert DEFAULT_HF_MODEL_REPO in readme_text

    manifest = format_space_manifest(report, repo_id="preview/porul-chunker-demo")
    assert "preview/porul-chunker-demo" in manifest
    assert "index.html" in manifest
    assert "app.js" in manifest


def test_real_static_space_html_css_and_wasm_integrity() -> None:
    html_text = (_SPACE_DIR / "index.html").read_text(encoding="utf-8")
    css_text = (_SPACE_DIR / "styles.css").read_text(encoding="utf-8")
    js_text = (_SPACE_DIR / "app.js").read_text(encoding="utf-8")

    # CDN & HTML hooks
    assert "cdn.jsdelivr.net/npm/onnxruntime-web@1.20.1/dist/ort.min.js" in html_text
    assert 'href="styles.css"' in html_text
    assert 'src="app.js"' in html_text
    assert "1. Heading-Free Prose" in html_text
    assert "2. Code &amp; Table Integrity" in html_text
    assert "3. Multi-Section Doc" in html_text
    assert "Compare Chunkers" in html_text
    assert "Copy JSON" in html_text

    # Crisp light aesthetic
    assert "color-scheme: light" in css_text
    assert "--bg-page: #f8fafc;" in css_text
    assert "--bg-card: #ffffff;" in css_text
    assert "--text-primary: #0f172a;" in css_text

    # Critical WASM settings (no SharedArrayBuffer COOP/COEP dependency) & HF artifact fetches
    assert "ort.env.wasm.wasmPaths" in js_text
    assert "ort.env.wasm.numThreads = 1" in js_text
    assert "ort.env.wasm.proxy = false" in js_text
    assert "caches" in js_text
    assert "porul-chunker-v0.1" in js_text
    for required_file in ("config.json", "porul_config.json", "vocab.txt", "model_int8.onnx"):
        assert required_file in js_text

    # WordPiece special tokens + sliding-window inference + ChunkPlanner parity
    assert re.search(r"cls_token_id\s*\?\?.*101", js_text)
    assert re.search(r"sep_token_id\s*\?\?.*102", js_text)
    assert "max_seq_len" in js_text
    assert "max_unit_tokens" in js_text
    assert "splitMarkdownTable" in js_text
    assert "[Section:" in js_text


def test_validate_space_bundle_rejects_invalid_static_bundles(tmp_path: Path) -> None:
    missing_dir = tmp_path / "does_not_exist"
    with pytest.raises(FileNotFoundError, match="does not exist"):
        validate_space_bundle(missing_dir)

    bundle = tmp_path / "space"
    _create_valid_static_space_dir(bundle)
    (bundle / "index.html").unlink()
    with pytest.raises(FileNotFoundError, match=r"index\.html"):
        validate_space_bundle(bundle)

    _create_valid_static_space_dir(bundle)
    (bundle / "README.md").write_text("# No YAML frontmatter\n", encoding="utf-8")
    with pytest.raises(ValueError, match="YAML frontmatter"):
        validate_space_bundle(bundle)

    _create_valid_static_space_dir(bundle)
    readme = (bundle / "README.md").read_text(encoding="utf-8")
    (bundle / "README.md").write_text(
        readme.replace("sdk: static", "sdk: gradio"),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="Expected sdk='static'"):
        validate_space_bundle(bundle)

    _create_valid_static_space_dir(bundle)
    (bundle / "app.js").write_text("console.log('broken');\n", encoding="utf-8")
    with pytest.raises(ValueError, match=r"ort\.env\.wasm\.numThreads = 1"):
        validate_space_bundle(bundle)


def test_publish_space_dry_run_makes_no_network_calls(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    bundle = tmp_path / "space"
    _create_valid_static_space_dir(bundle)

    monkeypatch.setitem(sys.modules, "huggingface_hub", None)

    exit_code = main(
        [
            "--space-dir",
            str(bundle),
            "--repo-id",
            "preview/porul-chunker-demo",
            "--dry-run",
        ]
    )
    assert exit_code == 0
    captured = capsys.readouterr()
    assert "preview/porul-chunker-demo" in captured.out
    assert "Dry run complete" in captured.out


def test_publish_space_uploads_static_sdk_via_hf_api_mock(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    bundle = tmp_path / "space"
    _create_valid_static_space_dir(bundle)

    recorded_calls: list[tuple[str, dict[str, Any]]] = []

    class _FakeHfApi:
        def create_repo(self, **kwargs: Any) -> None:
            recorded_calls.append(("create_repo", kwargs))

        def upload_folder(self, **kwargs: Any) -> None:
            recorded_calls.append(("upload_folder", kwargs))

    fake_hf_module = ModuleType("huggingface_hub")
    fake_hf_module.HfApi = _FakeHfApi  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "huggingface_hub", fake_hf_module)

    report = publish_space(
        space_dir=bundle,
        repo_id="elavarasant/porul-chunker-demo",
        private=False,
        dry_run=False,
    )

    assert report.total_bytes > 0
    assert [name for name, _ in recorded_calls] == ["create_repo", "upload_folder"]

    create_kwargs = recorded_calls[0][1]
    assert create_kwargs == {
        "repo_id": "elavarasant/porul-chunker-demo",
        "repo_type": "space",
        "space_sdk": "static",
        "private": False,
        "exist_ok": True,
    }

    upload_kwargs = recorded_calls[1][1]
    assert upload_kwargs["folder_path"] == str(bundle)
    assert upload_kwargs["repo_id"] == "elavarasant/porul-chunker-demo"
    assert upload_kwargs["repo_type"] == "space"
