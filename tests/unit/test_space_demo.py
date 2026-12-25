"""Unit and smoke tests for the Gradio live demo in space/ and training/publish_space.py."""

from __future__ import annotations

import json
import re
import sys
import warnings
from pathlib import Path
from types import ModuleType
from typing import Any

import gradio as gr
import pytest

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from space.app import (  # noqa: E402
    _APP_CSS,
    _PRESET_1_HEADING_FREE,
    _PRESET_2_CODE_AND_TABLE,
    _PRESET_3_NESTED_ARCH,
    LIGHT_THEME,
    MODE_HEURISTIC,
    MODE_HYBRID_ONNX,
    MODE_PURE_NEURAL,
    build_demo,
    demo,
    run_comparison,
)
from training.publish_space import (  # noqa: E402
    format_space_manifest,
    main,
    publish_space,
    validate_space_bundle,
)

_SPACE_DIR = _REPO_ROOT / "space"


def _create_valid_space_dir(space_dir: Path) -> None:
    space_dir.mkdir(parents=True, exist_ok=True)
    (space_dir / "README.md").write_text(
        "---\n"
        "title: Test PorulChunker Demo\n"
        "emoji: ⚡\n"
        "colorFrom: slate\n"
        "colorTo: blue\n"
        "sdk: gradio\n"
        "app_file: app.py\n"
        "pinned: false\n"
        "license: apache-2.0\n"
        "models:\n"
        "  - elavarasant/porul-chunker-v0.1\n"
        "---\n\n"
        "# Demo\n",
        encoding="utf-8",
    )
    (space_dir / "requirements.txt").write_text(
        "porul-chunker[onnx]>=0.1.0\ngradio>=5.0.0\n",
        encoding="utf-8",
    )
    (space_dir / "app.py").write_text(
        "import gradio as gr\nfrom porul_chunker import PorulChunker\n",
        encoding="utf-8",
    )


def test_space_demo_builds_gradio_blocks_without_warnings() -> None:
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", UserWarning)
        warnings.simplefilter("always", DeprecationWarning)
        rebuilt = build_demo()

    assert isinstance(demo, gr.Blocks)
    assert isinstance(rebuilt, gr.Blocks)
    gradio_warnings = [
        str(w.message)
        for w in caught
        if issubclass(w.category, DeprecationWarning)
        or "moved from the Blocks constructor" in str(w.message)
        or "deprecated" in str(w.message).lower()
    ]
    assert gradio_warnings == []


def test_light_theme_and_css_force_light_contrast_in_dark_mode() -> None:
    theme_css_fn: Any = LIGHT_THEME._get_theme_css
    theme_css = str(theme_css_fn())
    assert ":root.dark" in theme_css
    dark_section = theme_css.split(":root.dark", 1)[1]
    assert "--body-background-fill: #f8fafc;" in dark_section
    assert "--background-fill-primary: #ffffff;" in dark_section
    assert "--body-text-color: #0f172a;" in dark_section
    assert "--button-primary-background-fill: #0f172a;" in dark_section
    assert "--button-primary-text-color: #ffffff;" in dark_section

    assert "color-scheme: light !important;" in _APP_CSS
    assert ":root.dark" in _APP_CSS
    assert "--body-background-fill: #f8fafc !important;" in _APP_CSS
    assert "--body-text-color: #0f172a !important;" in _APP_CSS

    comp_html, insp_html, _ = run_comparison(
        _PRESET_1_HEADING_FREE,
        256,
        0.55,
        MODE_HYBRID_ONNX,
        True,
    )
    assert "color: #0f172a !important;" in comp_html
    assert "porul-card-ok" in comp_html
    assert "porul-card-neutral" in comp_html
    assert "color: #0f172a !important;" in insp_html


def test_preset_1_heading_free_splits_into_three_semantic_chunks() -> None:
    comp_html, insp_html, raw_json = run_comparison(
        _PRESET_1_HEADING_FREE,
        256,
        0.55,
        MODE_HYBRID_ONNX,
        True,
    )

    assert comp_html.strip()
    assert insp_html.strip()
    assert "0 broken code/table blocks" in comp_html
    assert "SPLIT" in insp_html
    assert "CONTINUE" in insp_html

    latency_match = re.search(r"chunks · ([0-9]+\.[0-9]+) ms", comp_html)
    assert latency_match is not None
    assert float(latency_match.group(1)) > 0.0

    chunks = json.loads(raw_json)
    assert isinstance(chunks, list)
    assert len(chunks) == 3

    expected_keys = {
        "chunk_id",
        "embed_text",
        "raw_content",
        "chunk_type",
        "token_count",
        "metadata",
    }
    for chunk in chunks:
        assert expected_keys.issubset(chunk.keys())
        assert chunk["token_count"] > 0

    assert "PostgreSQL Write-Ahead Logging" in chunks[0]["raw_content"]
    assert "Span<T>" in chunks[1]["raw_content"]
    assert "HNSW" in chunks[2]["raw_content"]


def test_preset_2_preserves_atomic_code_and_repeats_table_headers() -> None:
    comp_html, insp_html, raw_json = run_comparison(
        _PRESET_2_CODE_AND_TABLE,
        256,
        0.55,
        MODE_HYBRID_ONNX,
        True,
    )

    assert insp_html.strip()
    assert "0 broken code/table blocks" in comp_html
    assert "BROKEN CODE / TABLE" in comp_html

    broken_matches = re.findall(r">(\d+) broken code/table blocks<", comp_html)
    assert len(broken_matches) == 2
    assert int(broken_matches[0]) == 0
    assert int(broken_matches[1]) >= 1

    chunks = json.loads(raw_json)
    code_chunks = [c for c in chunks if c["metadata"]["has_code"]]
    assert len(code_chunks) == 1
    assert "def build_rag_chunks" in code_chunks[0]["raw_content"]
    assert '"has_table": chunk.metadata.has_table' in code_chunks[0]["raw_content"]

    # Force a tight max_tokens budget so the 8-row Markdown table splits across sub-chunks.
    _, _, small_json = run_comparison(
        _PRESET_2_CODE_AND_TABLE,
        128,
        0.55,
        MODE_HYBRID_ONNX,
        True,
    )
    small_chunks = json.loads(small_json)
    table_chunks = [c for c in small_chunks if c["metadata"]["has_table"]]
    assert len(table_chunks) >= 2
    for t_chunk in table_chunks:
        lines = [line.strip() for line in t_chunk["raw_content"].splitlines() if line.strip()]
        assert lines[0].startswith("| Engine | Mode |")
        assert lines[1].startswith("| ---")


def test_preset_3_breadcrumbs_and_show_embed_text_toggle() -> None:
    comp_with_embed, insp_html, raw_json = run_comparison(
        _PRESET_3_NESTED_ARCH,
        256,
        0.55,
        MODE_HYBRID_ONNX,
        True,
    )
    comp_raw_only, _, _ = run_comparison(
        _PRESET_3_NESTED_ARCH,
        256,
        0.55,
        MODE_HYBRID_ONNX,
        False,
    )

    right_with_embed = comp_with_embed.split("PorulChunker Output", 1)[1]
    right_raw_only = comp_raw_only.split("PorulChunker Output", 1)[1]

    assert insp_html.strip()
    assert "[Section: Distributed Search Architecture" in right_with_embed
    assert "[Section: Distributed Search Architecture" not in right_raw_only

    chunks = json.loads(raw_json)
    assert any(chunk["embed_text"].startswith("[Section:") for chunk in chunks)
    assert all(not chunk["raw_content"].startswith("[Section:") for chunk in chunks)


def test_detector_modes_and_empty_input() -> None:
    _, _, neural_json = run_comparison(
        _PRESET_1_HEADING_FREE,
        256,
        0.55,
        MODE_PURE_NEURAL,
        True,
    )
    neural_chunks = json.loads(neural_json)
    assert len(neural_chunks) == 3

    _, _, heuristic_json = run_comparison(
        _PRESET_3_NESTED_ARCH,
        256,
        0.55,
        MODE_HEURISTIC,
        True,
    )
    heuristic_chunks = json.loads(heuristic_json)
    assert len(heuristic_chunks) >= 2

    empty_comp, empty_insp, empty_json = run_comparison(
        "   \n\t ",
        256,
        0.55,
        MODE_HYBRID_ONNX,
        True,
    )
    assert empty_json == "[]"
    assert "Paste Markdown" in empty_comp
    assert "Paste Markdown" in empty_insp


def test_validate_real_space_bundle_passes() -> None:
    report = validate_space_bundle(_SPACE_DIR)
    rel_paths = {entry.relative_path for entry in report.files}
    assert {"README.md", "requirements.txt", "app.py"}.issubset(rel_paths)
    assert report.total_bytes > 0

    manifest = format_space_manifest(report, repo_id="preview/porul-chunker-demo")
    assert "preview/porul-chunker-demo" in manifest
    assert "app.py" in manifest


def test_validate_space_bundle_rejects_invalid_bundles(tmp_path: Path) -> None:
    missing_dir = tmp_path / "does_not_exist"
    with pytest.raises(FileNotFoundError, match="does not exist"):
        validate_space_bundle(missing_dir)

    bundle = tmp_path / "space"
    _create_valid_space_dir(bundle)
    (bundle / "app.py").unlink()
    with pytest.raises(FileNotFoundError, match=r"app\.py"):
        validate_space_bundle(bundle)

    _create_valid_space_dir(bundle)
    (bundle / "README.md").write_text("# No YAML frontmatter\n", encoding="utf-8")
    with pytest.raises(ValueError, match="YAML frontmatter"):
        validate_space_bundle(bundle)

    _create_valid_space_dir(bundle)
    readme = (bundle / "README.md").read_text(encoding="utf-8")
    (bundle / "README.md").write_text(
        readme.replace("sdk: gradio", "sdk: streamlit"),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="Expected sdk='gradio'"):
        validate_space_bundle(bundle)

    _create_valid_space_dir(bundle)
    (bundle / "README.md").write_text(
        "---\ntitle: Incomplete\nsdk: gradio\napp_file: app.py\npinned: false\n---\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="missing required key"):
        validate_space_bundle(bundle)


def test_publish_space_dry_run_makes_no_network_calls(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    bundle = tmp_path / "space"
    _create_valid_space_dir(bundle)

    # Ensure --dry-run succeeds even if huggingface_hub cannot be imported.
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


def test_publish_space_uploads_via_hf_api_mock(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    bundle = tmp_path / "space"
    _create_valid_space_dir(bundle)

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
        private=True,
        dry_run=False,
    )

    assert report.total_bytes > 0
    assert [name for name, _ in recorded_calls] == ["create_repo", "upload_folder"]

    create_kwargs = recorded_calls[0][1]
    assert create_kwargs == {
        "repo_id": "elavarasant/porul-chunker-demo",
        "repo_type": "space",
        "space_sdk": "gradio",
        "private": True,
        "exist_ok": True,
    }

    upload_kwargs = recorded_calls[1][1]
    assert upload_kwargs["folder_path"] == str(bundle)
    assert upload_kwargs["repo_id"] == "elavarasant/porul-chunker-demo"
    assert upload_kwargs["repo_type"] == "space"
