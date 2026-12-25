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
from porul_chunker.adapters.detectors import OnnxBoundaryDetector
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
        input_ids: list[int] = feed["input_ids"].tolist()[0]
        logits = [
            [-3.0, 3.0] if tok_id in self._split_tokens else [3.0, -3.0]
            for tok_id in input_ids
        ]
        return [_FakeNumpyArray([logits])]


def _install_fake_onnx_stack(
    monkeypatch: pytest.MonkeyPatch,
    *,
    input_names: tuple[str, ...] = ("input_ids", "attention_mask", "token_type_ids"),
    split_tokens: set[int] | None = None,
    cls_id: int = 101,
    snapshot_dir: Path | None = None,
) -> dict[str, Any]:
    state: dict[str, Any] = {"sessions": [], "tokenizers": [], "snapshots": []}

    fake_ort = ModuleType("onnxruntime")

    def _make_session(model_path: str, providers: list[str] | None = None) -> _FakeSession:
        sess = _FakeSession(input_names=input_names, split_tokens=split_tokens)
        state["sessions"].append((model_path, providers, sess))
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
    max_seq_len: int = 512,
) -> None:
    bundle_dir.mkdir(parents=True, exist_ok=True)
    (bundle_dir / "model_int8.onnx").write_bytes(b"int8")
    (bundle_dir / "model.onnx").write_bytes(b"fp32")
    (bundle_dir / "tokenizer.json").write_text("{}", encoding="utf-8")
    (bundle_dir / "porul_config.json").write_text(
        json.dumps(
            {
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
        ),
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
    assert len(session.seen_feeds) >= 2  # max_seq_len=24 forced multi-window split
    assert "token_type_ids" in session.seen_feeds[0]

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
    detector = OnnxBoundaryDetector(model_path=_REAL_MODEL_DIR, quantized=True)
    assert detector.optimal_threshold == pytest.approx(0.65)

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
    assert chunker.config.boundary_threshold == pytest.approx(0.65)
    chunks = chunker.chunk_text("\n\n".join(b.content for b in blocks), format="md")
    assert len(chunks) >= 1
