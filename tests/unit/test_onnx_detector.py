"""Unit and local-artifact integration tests for OnnxBoundaryDetector."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import Any

import pytest

from porul_chunker import (
    Block,
    BlockType,
    BoundaryDetectionError,
    BoundaryDetectorPort,
    ChunkerConfig,
    PorulChunker,
)
from porul_chunker.adapters.detectors import DEFAULT_HF_REPO_ID, OnnxBoundaryDetector
from porul_chunker.adapters.detectors._windowing import (
    PackedInferenceWindow,
    pad_window_batch,
)
from porul_chunker.cli.main import main as cli_main

_REPO_ROOT = Path(__file__).resolve().parents[2]
_REAL_MODEL_DIR = _REPO_ROOT / "models" / "porul-v0.1"


class _FakeNumpyArray:
    def __init__(self, data: Any) -> None:
        self._data = data

    def __getitem__(self, item: Any) -> Any:
        return self._data[item]

    def tolist(self) -> Any:
        return self._data


class _FakeNumpyModule(ModuleType):
    int64 = "int64"
    bool_ = bool
    ndarray = _FakeNumpyArray

    @staticmethod
    def isscalar(obj: Any) -> bool:
        return isinstance(obj, int | float | bool | str)

    @staticmethod
    def asarray(data: Any, dtype: Any = None) -> _FakeNumpyArray:
        _ = dtype
        return _FakeNumpyArray(data)

    @staticmethod
    def zeros(shape: tuple[int, int], dtype: Any = None) -> _FakeNumpyArray:
        _ = dtype
        rows, cols = shape
        return _FakeNumpyArray([[0] * cols for _ in range(rows)])


class _FakeTokenizerInstance:
    def __init__(
        self,
        *,
        cls_id: int = 101,
        sep_id: int = 102,
        pad_id: int = 0,
    ) -> None:
        self.cls_id = cls_id
        self.sep_id = sep_id
        self.pad_id = pad_id
        self.no_truncation_called = False
        self.no_padding_called = False

    def no_truncation(self) -> None:
        self.no_truncation_called = True

    def no_padding(self) -> None:
        self.no_padding_called = True

    def token_to_id(self, token: str) -> int | None:
        mapping = {"[CLS]": self.cls_id, "[SEP]": self.sep_id, "[PAD]": self.pad_id}
        return mapping.get(token)

    def encode(self, text: str, add_special_tokens: bool = False) -> SimpleNamespace:
        _ = add_special_tokens
        ids = [1000 + (abs(hash(tok)) % 4000) for tok in text.split()]
        return SimpleNamespace(ids=ids)


class _FakeSession:
    def __init__(self, input_names: tuple[str, ...], split_tokens: set[int] | None = None) -> None:
        self._input_names = input_names
        self._split_tokens = split_tokens or set()
        self.seen_feeds: list[dict[str, Any]] = []

    def get_inputs(self) -> list[SimpleNamespace]:
        return [SimpleNamespace(name=name) for name in self._input_names]

    def run(self, _outputs: Any, feed: dict[str, Any]) -> list[_FakeNumpyArray]:
        self.seen_feeds.append(feed)
        batch_input_ids: list[list[int]] = feed["input_ids"].tolist()
        batch_logits = [
            [
                [-3.0, 3.0] if tok_id in self._split_tokens else [3.0, -3.0]
                for tok_id in row
            ]
            for row in batch_input_ids
        ]
        return [_FakeNumpyArray(batch_logits)]


class _FakeSessionOptions:
    def __init__(self) -> None:
        self.graph_optimization_level: Any = None
        self.execution_mode: Any = None
        self.intra_op_num_threads: int = 0
        self.inter_op_num_threads: int = 0


def _install_fake_onnx_stack(
    monkeypatch: pytest.MonkeyPatch,
    *,
    input_names: tuple[str, ...] = ("input_ids", "attention_mask", "token_type_ids"),
    split_tokens: set[int] | None = None,
    cls_id: int = 101,
    snapshot_dir: Path | None = None,
) -> dict[str, Any]:
    state: dict[str, Any] = {
        "sessions": [],
        "session_options": [],
        "tokenizers": [],
        "snapshots": [],
    }

    fake_ort = ModuleType("onnxruntime")
    fake_ort.SessionOptions = _FakeSessionOptions  # type: ignore[attr-defined]
    fake_ort.GraphOptimizationLevel = SimpleNamespace(  # type: ignore[attr-defined]
        ORT_ENABLE_ALL="ORT_ENABLE_ALL"
    )
    fake_ort.ExecutionMode = SimpleNamespace(  # type: ignore[attr-defined]
        ORT_SEQUENTIAL="ORT_SEQUENTIAL"
    )

    def _make_session(
        model_path: str,
        providers: list[str] | None = None,
        sess_options: _FakeSessionOptions | None = None,
    ) -> _FakeSession:
        sess = _FakeSession(input_names=input_names, split_tokens=split_tokens)
        state["sessions"].append((model_path, providers, sess))
        state["session_options"].append(sess_options)
        return sess

    fake_ort.InferenceSession = _make_session  # type: ignore[attr-defined]

    fake_tokenizers = ModuleType("tokenizers")

    class _TokenizerLoader:
        @staticmethod
        def from_file(path: str) -> _FakeTokenizerInstance:
            tok = _FakeTokenizerInstance(cls_id=cls_id)
            state["tokenizers"].append((path, tok))
            return tok

    fake_tokenizers.Tokenizer = _TokenizerLoader  # type: ignore[attr-defined]

    fake_hf = ModuleType("huggingface_hub")

    def _snapshot_download(**kwargs: Any) -> str:
        state["snapshots"].append(kwargs)
        if snapshot_dir is None:
            raise RuntimeError("snapshot unavailable")
        return str(snapshot_dir)

    fake_hf.snapshot_download = _snapshot_download  # type: ignore[attr-defined]

    monkeypatch.setitem(sys.modules, "onnxruntime", fake_ort)
    monkeypatch.setitem(sys.modules, "tokenizers", fake_tokenizers)
    monkeypatch.setitem(sys.modules, "numpy", _FakeNumpyModule("numpy"))
    monkeypatch.setitem(sys.modules, "huggingface_hub", fake_hf)
    return state


def _write_fake_bundle(
    bundle_dir: Path,
    *,
    optimal_threshold: float = 0.65,
    optimal_threshold_int8: float | None = None,
    max_seq_len: int = 512,
) -> None:
    bundle_dir.mkdir(parents=True, exist_ok=True)
    (bundle_dir / "model_int8.onnx").write_bytes(b"int8")
    (bundle_dir / "model.onnx").write_bytes(b"fp32")
    (bundle_dir / "tokenizer.json").write_text("{}", encoding="utf-8")
    config_payload: dict[str, Any] = {
        "model_name": "BAAI/bge-small-en-v1.5",
        "optimal_threshold": optimal_threshold,
        "max_seq_len": max_seq_len,
        "max_unit_tokens": 96,
        "left_context_units": 2,
        "right_context_units": 2,
        "cls_token_id": 101,
        "sep_token_id": 102,
        "pad_token_id": 0,
        "unk_token_id": 100,
        "onnx_fp32_filename": "model.onnx",
        "onnx_int8_filename": "model_int8.onnx",
    }
    if optimal_threshold_int8 is not None:
        config_payload["optimal_threshold_int8"] = optimal_threshold_int8
    (bundle_dir / "porul_config.json").write_text(
        json.dumps(config_payload),
        encoding="utf-8",
    )


def test_onnx_detector_local_quantized_and_fp32_mocked(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    bundle_dir = tmp_path / "porul-v0.1"
    _write_fake_bundle(bundle_dir, optimal_threshold=0.65, max_seq_len=24)

    # Mark token ID of "SPLIT_MARKER" as positive boundary class.
    split_tok_id = _FakeTokenizerInstance().encode("SPLIT_MARKER").ids[0]
    state = _install_fake_onnx_stack(
        monkeypatch,
        input_names=("input_ids", "attention_mask", "token_type_ids"),
        split_tokens={split_tok_id},
    )

    detector = OnnxBoundaryDetector(model_path=bundle_dir, quantized=True)
    assert isinstance(detector, BoundaryDetectorPort)
    assert detector.optimal_threshold == pytest.approx(0.65)
    assert detector.quantized is True

    blocks = [
        Block(block_id=f"b{i}", block_type=BlockType.PARAGRAPH, content=text)
        for i, text in enumerate(
            [
                "SPLIT_MARKER even on unit zero",
                "normal body one with several tokens",
                "SPLIT_MARKER topic shift paragraph here",
                "continuation words inside second topic",
                "more details in second topic",
                "SPLIT_MARKER third topic starts cleanly",
            ]
        )
    ]

    probs = detector.predict_boundaries(blocks)
    assert len(probs) == len(blocks)
    assert probs[0] == 0.0
    assert probs[1] < 0.05
    assert probs[2] > 0.95
    assert probs[3] < 0.05
    assert probs[5] > 0.95

    loaded_model_path, providers, session = state["sessions"][0]
    assert Path(loaded_model_path).name == "model_int8.onnx"
    assert providers == ["CPUExecutionProvider"]
    # max_seq_len=24 splits 6 blocks across >=2 windows batched together with dynamic seq_len <= 24.
    total_batched_windows = sum(len(feed["input_ids"].tolist()) for feed in session.seen_feeds)
    assert total_batched_windows >= 2
    assert len(session.seen_feeds[0]["input_ids"].tolist()[0]) <= 24
    assert "token_type_ids" in session.seen_feeds[0]

    sess_opts = state["session_options"][0]
    assert sess_opts is not None
    assert sess_opts.graph_optimization_level == "ORT_ENABLE_ALL"
    assert sess_opts.execution_mode == "ORT_SEQUENTIAL"
    assert sess_opts.intra_op_num_threads == 2
    assert sess_opts.inter_op_num_threads == 1

    _, tok_instance = state["tokenizers"][0]
    assert tok_instance.no_truncation_called is True
    assert tok_instance.no_padding_called is True

    # Verify quantized=False loads model.onnx and omits token_type_ids when absent in graph inputs.
    state_fp32 = _install_fake_onnx_stack(
        monkeypatch,
        input_names=("input_ids", "attention_mask"),
        split_tokens={split_tok_id},
    )
    fp32_detector = OnnxBoundaryDetector(model_path=bundle_dir, quantized=False)
    fp32_probs = fp32_detector.predict_boundaries(blocks)
    assert fp32_probs == pytest.approx(probs)
    assert Path(state_fp32["sessions"][0][0]).name == "model.onnx"
    assert "token_type_ids" not in state_fp32["sessions"][0][2].seen_feeds[0]


def test_onnx_detector_hub_download_and_validation_errors(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    snapshot_dir = tmp_path / "hf_snapshot"
    _write_fake_bundle(snapshot_dir, optimal_threshold=0.70)
    state = _install_fake_onnx_stack(monkeypatch, snapshot_dir=snapshot_dir)

    hub_detector = OnnxBoundaryDetector(repo_id="elavarasan-2003/porul-boundary-v1", quantized=True)
    probs = hub_detector.predict_boundaries(
        [
            Block(block_id="0", block_type=BlockType.PARAGRAPH, content="First unit"),
            Block(block_id="1", block_type=BlockType.PARAGRAPH, content="Second unit"),
        ]
    )
    assert probs[0] == 0.0
    assert hub_detector.optimal_threshold == pytest.approx(0.70)
    assert state["snapshots"][0]["repo_id"] == "elavarasan-2003/porul-boundary-v1"
    assert state["snapshots"][0]["allow_patterns"] == [
        "config.json",
        "model_int8.onnx",
        "tokenizer.json",
        "tokenizer_config.json",
        "porul_config.json",
    ]

    # Verify quantized=False requests only model.onnx (never model_int8.onnx) + config.json.
    fp32_hub_detector = OnnxBoundaryDetector(
        repo_id="elavarasan-2003/porul-boundary-v1",
        quantized=False,
    )
    fp32_hub_detector.load()
    assert state["snapshots"][1]["allow_patterns"] == [
        "config.json",
        "model.onnx",
        "tokenizer.json",
        "tokenizer_config.json",
        "porul_config.json",
    ]

    # Verify PorulChunker(detector="onnx") defaults cleanly to DEFAULT_HF_REPO_ID.
    default_chunker = PorulChunker(detector="onnx")
    assert isinstance(default_chunker.detector, OnnxBoundaryDetector)
    assert default_chunker.detector.model_id_or_path == DEFAULT_HF_REPO_ID
    assert state["snapshots"][2]["repo_id"] == DEFAULT_HF_REPO_ID
    assert state["snapshots"][2]["allow_patterns"] == [
        "config.json",
        "model_int8.onnx",
        "tokenizer.json",
        "tokenizer_config.json",
        "porul_config.json",
    ]

    # Special token mismatch raises BoundaryDetectionError.
    _install_fake_onnx_stack(monkeypatch, cls_id=999, snapshot_dir=snapshot_dir)
    bad_tok_detector = OnnxBoundaryDetector(model_path=snapshot_dir)
    with pytest.raises(BoundaryDetectionError, match="special token"):
        bad_tok_detector.load()

    # Conflicting arguments and missing local model raise BoundaryDetectionError.
    with pytest.raises(BoundaryDetectionError):
        OnnxBoundaryDetector(model_path=snapshot_dir, repo_id="org/repo")

    with pytest.raises(BoundaryDetectionError):
        OnnxBoundaryDetector(model_path=tmp_path / "missing_dir").load()

    monkeypatch.setitem(sys.modules, "onnxruntime", None)
    with pytest.raises(BoundaryDetectionError, match="onnxruntime"):
        OnnxBoundaryDetector(model_path=snapshot_dir).load()


def test_facade_and_cli_with_mocked_onnx_model(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    bundle_dir = tmp_path / "porul-v0.1"
    _write_fake_bundle(bundle_dir, optimal_threshold=0.65)
    split_tok_id = _FakeTokenizerInstance().encode("TOPIC_SHIFT").ids[0]
    _install_fake_onnx_stack(monkeypatch, split_tokens={split_tok_id})

    chunker = PorulChunker(model_path=bundle_dir)
    assert isinstance(chunker.detector, OnnxBoundaryDetector)
    assert chunker.config.boundary_threshold == pytest.approx(0.65)

    # Lower min_tokens so each short topic remains its own chunk.
    chunker_short = PorulChunker(
        config=ChunkerConfig(min_tokens=1, max_tokens=200, boundary_threshold=0.65),
        model_path=bundle_dir,
    )
    chunks = chunker_short.chunk_text(
        "PostgreSQL WAL ensures crash safety.\n\n"
        "TOPIC_SHIFT C# Span<T> provides zero-allocation slicing.",
        format="md",
    )
    assert len(chunks) == 2

    doc_path = tmp_path / "topics.md"
    doc_path.write_text("Intro paragraph.\n\nTOPIC_SHIFT Next topic.\n", encoding="utf-8")
    exit_code = cli_main(
        [
            str(doc_path),
            "--min-tokens",
            "1",
            "--model-path",
            str(bundle_dir),
            "--json",
        ]
    )
    assert exit_code == 0
    payload = json.loads(capsys.readouterr().out)
    assert len(payload) == 2

    with pytest.raises(BoundaryDetectionError):
        PorulChunker(detector="unknown_detector")


@pytest.mark.skipif(
    not _REAL_MODEL_DIR.is_dir(),
    reason="Local models/porul-v0.1 weights not present",
)
def test_real_onnx_model_integration() -> None:
    porul_cfg = json.loads((_REAL_MODEL_DIR / "porul_config.json").read_text(encoding="utf-8"))
    expected_int8_threshold = float(
        porul_cfg.get("optimal_threshold_int8", porul_cfg["optimal_threshold"])
    )
    detector = OnnxBoundaryDetector(model_path=_REAL_MODEL_DIR, quantized=True)
    assert detector.optimal_threshold == pytest.approx(expected_int8_threshold)

    blocks = [
        Block(
            block_id="0",
            block_type=BlockType.PARAGRAPH,
            content=(
                "PostgreSQL Write-Ahead Logging (WAL) records every page modification to an "
                "append-only log before flushing dirty buffers to disk, guaranteeing durability."
            ),
        ),
        Block(
            block_id="1",
            block_type=BlockType.PARAGRAPH,
            content=(
                "During crash recovery, PostgreSQL replays WAL records from the last checkpoint "
                "LSN so committed transactions are never lost."
            ),
        ),
        Block(
            block_id="2",
            block_type=BlockType.PARAGRAPH,
            content=(
                "In C#, Span<T> represents a contiguous region of arbitrary memory on the stack "
                "or managed heap without allocating extra arrays."
            ),
        ),
        Block(
            block_id="3",
            block_type=BlockType.PARAGRAPH,
            content=(
                "Because Span<T> is a ref struct, it cannot escape to the heap and enables "
                "zero-allocation string and buffer slicing in high-throughput services."
            ),
        ),
    ]

    probs = detector.predict_boundaries(blocks)
    assert len(probs) == 4
    assert probs[0] == 0.0
    assert all(0.0 <= p <= 1.0 for p in probs)
    assert probs[2] > probs[1]

    chunker = PorulChunker(model_path=_REAL_MODEL_DIR)
    assert chunker.config.boundary_threshold == pytest.approx(expected_int8_threshold)
    chunks = chunker.chunk_text("\n\n".join(b.content for b in blocks), format="md")
    assert len(chunks) >= 1


def test_dynamic_batch_padding_and_separate_int8_threshold(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    w1 = PackedInferenceWindow(0, [101, 10, 11, 102], [1, 1, 1, 1], (0,), ((0, 1),))
    w2 = PackedInferenceWindow(1, [101, 12, 13, 14, 15, 102], [1] * 6, (1,), ((1, 1),))
    batch_ids, batch_mask = pad_window_batch([w1, w2], pad_token_id=0)
    assert len(batch_ids[0]) == 6  # Padded to max batch length (6), not 512.
    assert batch_ids[0] == [101, 10, 11, 102, 0, 0]
    assert batch_mask[0] == [1, 1, 1, 1, 0, 0]
    assert batch_ids[1] == [101, 12, 13, 14, 15, 102]

    bundle_dir = tmp_path / "calibrated"
    _write_fake_bundle(bundle_dir, optimal_threshold=0.65, optimal_threshold_int8=0.55)
    _install_fake_onnx_stack(monkeypatch)

    det_int8 = OnnxBoundaryDetector(
        model_path=bundle_dir,
        quantized=True,
        intra_op_num_threads=1,
    )
    det_fp32 = OnnxBoundaryDetector(model_path=bundle_dir, quantized=False)
    assert det_int8.optimal_threshold == pytest.approx(0.55)
    assert det_fp32.optimal_threshold == pytest.approx(0.65)
    assert det_int8.intra_op_num_threads == 1
    assert det_fp32.intra_op_num_threads == 2

    chunker_int8 = PorulChunker(model_path=bundle_dir, quantized=True)
    chunker_fp32 = PorulChunker(model_path=bundle_dir, quantized=False)
    assert chunker_int8.config.boundary_threshold == pytest.approx(0.55)
    assert chunker_fp32.config.boundary_threshold == pytest.approx(0.65)


def test_hybrid_structural_headings_and_micro_batching(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    bundle_dir = tmp_path / "hybrid"
    _write_fake_bundle(
        bundle_dir,
        optimal_threshold=0.65,
        optimal_threshold_int8=0.55,
        max_seq_len=16,
    )
    split_tok_id = _FakeTokenizerInstance().encode("SHIFT").ids[0]
    state = _install_fake_onnx_stack(monkeypatch, split_tokens={split_tok_id})

    blocks = [
        Block(block_id="0", block_type=BlockType.HEADING, content="H0 title", level=1),
        Block(block_id="1", block_type=BlockType.PARAGRAPH, content="body words one two"),
        Block(block_id="2", block_type=BlockType.HEADING, content="H1 title", level=2),
        Block(block_id="3", block_type=BlockType.PARAGRAPH, content="more words here now"),
        Block(block_id="4", block_type=BlockType.PARAGRAPH, content="SHIFT semantic topic"),
        Block(block_id="5", block_type=BlockType.PARAGRAPH, content="final words in block"),
        Block(block_id="6", block_type=BlockType.HEADING, content="H2 title", level=2),
        Block(block_id="7", block_type=BlockType.PARAGRAPH, content="closing text block"),
    ]

    hybrid = OnnxBoundaryDetector(model_path=bundle_dir, max_batch_size=2)
    assert hybrid.use_structural_headings is True
    assert hybrid.max_batch_size == 2
    hybrid_probs = hybrid.predict_boundaries(blocks)
    assert hybrid_probs[0] == 0.0  # Index 0 stays 0.0 even when HEADING.
    assert hybrid_probs[2] == 1.0  # Structural heading promoted to 1.0.
    assert hybrid_probs[6] == 1.0  # Structural heading promoted to 1.0.
    assert hybrid_probs[4] > 0.95  # Non-heading semantic shift preserved.

    # Verify micro-batching capped every ONNX call to max_batch_size=2.
    session = state["sessions"][0][2]
    assert len(session.seen_feeds) >= 2
    assert all(len(feed["input_ids"].tolist()) <= 2 for feed in session.seen_feeds)

    # Pure neural ablation disables structural heading promotion.
    pure_neural = OnnxBoundaryDetector(
        model_path=bundle_dir,
        use_structural_headings=False,
        max_batch_size=4,
    )
    assert pure_neural.use_structural_headings is False
    neural_probs = pure_neural.predict_boundaries(blocks)
    assert neural_probs[2] < 0.05
    assert neural_probs[6] < 0.05
    assert neural_probs[4] > 0.95
