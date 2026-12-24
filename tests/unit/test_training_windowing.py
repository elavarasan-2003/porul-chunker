"""Unit tests for training/windowing.py, training scripts, and Colab notebook."""

from __future__ import annotations

import ast
import json
import sys
from pathlib import Path

import pytest

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from training.export_onnx import build_arg_parser as build_export_arg_parser  # noqa: E402
from training.train_boundary import build_arg_parser as build_train_arg_parser  # noqa: E402
from training.train_boundary import compute_clamped_pos_weight  # noqa: E402
from training.windowing import (  # noqa: E402
    IGNORE_INDEX,
    UnitSample,
    compute_boundary_metrics,
    find_best_threshold,
    load_grouped_jsonl,
    pack_document_windows,
    reconstruct_unit_probabilities,
    truncate_unit_tokens,
)

TRAINING_DIR = _REPO_ROOT / "training"


def _word_tokenizer(text: str) -> list[int]:
    """Deterministic lightweight tokenizer mapping each whitespace token to a positive ID."""
    return [1000 + (abs(hash(tok)) % 5000) for tok in text.split()]


def _fixed_len_tokenizer(length: int) -> list[int]:
    return [2000 + idx for idx in range(length)]


def test_truncate_unit_tokens_head_and_tail() -> None:
    short = [1, 2, 3]
    assert truncate_unit_tokens(short, 96) == [1, 2, 3]

    long_tokens = list(range(1, 201))
    truncated = truncate_unit_tokens(long_tokens, 96)
    assert len(truncated) == 96
    assert truncated[:48] == list(range(1, 49))
    assert truncated[48:] == list(range(153, 201))

    odd_truncated = truncate_unit_tokens(long_tokens, 5)
    assert odd_truncated == [1, 2, 3, 199, 200]
    assert truncate_unit_tokens(long_tokens, 1) == [1]

    with pytest.raises(ValueError, match="max_unit_tokens"):
        truncate_unit_tokens(short, 0)


def test_long_document_splits_with_zero_dropped_or_double_scored_units() -> None:
    # 20 units * 30 tokens each = 600 tokens -> must split across multiple 512-token windows.
    units = [
        UnitSample(
            doc_id="long.md",
            unit_index=i,
            text=" ".join(f"w{i}_{k}" for k in range(30)),
            block_type="heading" if i % 4 == 0 else "paragraph",
            label=1 if (i > 0 and i % 4 == 0) else 0,
        )
        for i in range(20)
    ]

    windows = pack_document_windows(
        units,
        _word_tokenizer,
        max_seq_len=256,
        left_context_units=2,
        right_context_units=2,
        max_unit_tokens=96,
    )

    assert len(windows) >= 3
    scored_units: list[int] = []
    for w_idx, window in enumerate(windows):
        assert window.window_index == w_idx
        assert len(window.input_ids) <= 256
        assert len(window.input_ids) == len(window.attention_mask) == len(window.labels)
        scored_units.extend(window.target_unit_indices)

    # Every unit appears as target exactly once across all windows.
    assert scored_units == list(range(20))

    # Context overlap exists: window 1 includes units before its first target unit.
    assert windows[1].target_unit_indices[0] > 0
    assert len(windows[1].input_ids) > sum(
        len(_word_tokenizer(units[idx].text)) for idx in windows[1].target_unit_indices
    )


def test_exact_ignore_index_masking_on_special_subword_unit0_and_context() -> None:
    # Each unit produces 6 tokens; max_seq_len=26 -> max_body=24 (4 units max per window).
    units = [
        UnitSample(
            doc_id="mask.md",
            unit_index=i,
            text=" ".join(f"tok{i}_{k}" for k in range(6)),
            block_type="paragraph",
            label=1 if i in {2, 4, 6} else 0,
        )
        for i in range(8)
    ]

    windows = pack_document_windows(
        units,
        _word_tokenizer,
        max_seq_len=32,
        left_context_units=1,
        right_context_units=1,
        max_unit_tokens=10,
        cls_token_id=101,
        sep_token_id=102,
    )

    assert len(windows) >= 2
    for window in windows:
        # [CLS] and [SEP] are always masked.
        assert window.input_ids[0] == 101
        assert window.input_ids[-1] == 102
        assert window.labels[0] == IGNORE_INDEX
        assert window.labels[-1] == IGNORE_INDEX

        target_pos_map = dict(window.target_token_positions)
        expected_labeled_positions = {
            pos: (IGNORE_INDEX if unit_idx == 0 else units[unit_idx].label)
            for unit_idx, pos in target_pos_map.items()
        }

        for tok_pos, label in enumerate(window.labels):
            if tok_pos in expected_labeled_positions:
                assert label == expected_labeled_positions[tok_pos]
            else:
                assert label == IGNORE_INDEX


def test_oversized_code_or_table_unit_does_not_starve_window() -> None:
    giant_code = " ".join(f"stmt_{k}" for k in range(600))
    units = [
        UnitSample(
            doc_id="giant.md",
            unit_index=0,
            text="Intro text",
            block_type="heading",
            label=0,
        ),
        UnitSample(
            doc_id="giant.md",
            unit_index=1,
            text=giant_code,
            block_type="code",
            label=1,
        ),
        UnitSample(
            doc_id="giant.md",
            unit_index=2,
            text="After code",
            block_type="paragraph",
            label=1,
        ),
    ]

    windows = pack_document_windows(
        units,
        _word_tokenizer,
        max_seq_len=512,
        left_context_units=2,
        right_context_units=2,
        max_unit_tokens=96,
    )

    # All 3 units fit comfortably into a single window because the 600-token block is capped at 96.
    assert len(windows) == 1
    assert windows[0].target_unit_indices == (0, 1, 2)
    assert len(windows[0].input_ids) == 2 + 2 + 96 + 2


def test_reconstruct_unit_probabilities_and_unit0_clamp() -> None:
    units = [
        UnitSample(doc_id="p.md", unit_index=0, text="a b", block_type="heading", label=1),
        UnitSample(doc_id="p.md", unit_index=1, text="c d", block_type="paragraph", label=0),
        UnitSample(doc_id="p.md", unit_index=2, text="e f", block_type="paragraph", label=1),
        UnitSample(doc_id="p.md", unit_index=3, text="g h", block_type="paragraph", label=0),
    ]
    windows = pack_document_windows(
        units,
        _word_tokenizer,
        max_seq_len=12,
        left_context_units=1,
        right_context_units=1,
        max_unit_tokens=4,
    )

    # Even if logits at unit 0 strongly favor class 1, unit 0 probability must remain 0.0.
    window_logits: list[list[list[float]]] = []
    for window in windows:
        seq_logits = [[5.0, -5.0] for _ in window.input_ids]
        for unit_idx, pos in window.target_token_positions:
            if unit_idx in {0, 2}:
                seq_logits[pos] = [-4.0, 4.0]
        window_logits.append(seq_logits)

    probs = reconstruct_unit_probabilities(len(units), windows, window_logits)
    assert len(probs) == 4
    assert probs[0] == 0.0
    assert probs[1] < 0.01
    assert probs[2] > 0.99
    assert probs[3] < 0.01


def test_boundary_metrics_and_threshold_sweep() -> None:
    y_true = [0, 0, 1, 0, 1, 0, 1]
    y_probs = [0.0, 0.20, 0.62, 0.58, 0.72, 0.15, 0.66]

    metrics_at_50 = compute_boundary_metrics(y_true, y_probs, threshold=0.50)
    assert metrics_at_50.tp == 3
    assert metrics_at_50.fp == 1
    assert metrics_at_50.fn == 0
    assert metrics_at_50.precision == pytest.approx(0.75)
    assert metrics_at_50.recall == pytest.approx(1.0)
    assert metrics_at_50.f1 == pytest.approx(6.0 / 7.0)

    best_threshold, best_metrics = find_best_threshold(y_true, y_probs)
    assert best_threshold == pytest.approx(0.60)
    assert best_metrics.tp == 3
    assert best_metrics.fp == 0
    assert best_metrics.fn == 0
    assert best_metrics.f1 == pytest.approx(1.0)


def test_load_grouped_jsonl_and_pos_weight(tmp_path: Path) -> None:
    jsonl_path = tmp_path / "train.jsonl"
    rows = [
        {
            "doc_id": "d1.md",
            "unit_index": 1,
            "text": "second",
            "block_type": "paragraph",
            "label": 1,
        },
        {
            "doc_id": "d1.md",
            "unit_index": 0,
            "text": "first",
            "block_type": "heading",
            "label": 0,
        },
        {
            "doc_id": "d2.md",
            "unit_index": 0,
            "text": "only",
            "block_type": "paragraph",
            "label": 0,
        },
        {
            "doc_id": "d2.md",
            "unit_index": 1,
            "text": "cont",
            "block_type": "paragraph",
            "label": 0,
        },
        {
            "doc_id": "d2.md",
            "unit_index": 2,
            "text": "next",
            "block_type": "paragraph",
            "label": 0,
        },
    ]
    jsonl_path.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")

    docs = load_grouped_jsonl(jsonl_path)
    assert len(docs) == 2
    assert [u.unit_index for u in docs[0]] == [0, 1]
    # Across units[1:]: 1 positive, 2 negatives -> raw ratio 2.0 (within [1.5, 4.0]).
    assert compute_clamped_pos_weight(docs) == pytest.approx(2.0)


def test_training_scripts_syntax_cli_and_colab_notebook() -> None:
    for script_name in ("train_boundary.py", "export_onnx.py"):
        script_path = TRAINING_DIR / script_name
        source = script_path.read_text(encoding="utf-8")
        ast.parse(source, filename=str(script_path))

    train_args = build_train_arg_parser().parse_args([])
    assert train_args.model_name == "BAAI/bge-small-en-v1.5"
    assert train_args.epochs == 4
    assert train_args.batch_size == 16
    assert train_args.lr == pytest.approx(3e-5)
    assert train_args.seed == 42

    export_args = build_export_arg_parser().parse_args([])
    assert export_args.opset == 17

    nb_path = TRAINING_DIR / "colab_train_porul.ipynb"
    nb = json.loads(nb_path.read_text(encoding="utf-8"))
    assert nb["nbformat"] == 4
    assert isinstance(nb["cells"], list)
    assert len(nb["cells"]) >= 5

    code_cells = [c for c in nb["cells"] if c["cell_type"] == "code"]
    assert len(code_cells) >= 4
    joined_code = "\n".join("".join(c["source"]) for c in code_cells)
    assert "train_boundary.py" in joined_code
    assert "export_onnx.py" in joined_code
    assert "nvidia-smi" in joined_code
